"""設定サーバーのDiscord APIを読むMCPサーバー。Bot内はメモリ転送、外部クライアントはstdio。"""

import asyncio
import json
import logging
import re
import time
import unicodedata
from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, ImageContent, TextContent, Tool, ToolAnnotations

from .config import DiscordSettings
from .db import init_db
from .discord_context import KEYWORD_TOOL, keyword_scope
from .discord_users import author_context, message_users, prepare_author_contexts, resolve_users, search_users
from .emoji_images import load_emoji_parts
from .errors import AIKunError, InvalidInputError
from .history import DiscordHistoryAPI, shared_limiter
from .images import IMAGE_EXTENSIONS, image_data_url
from .mcp_session import memory_session
from .sticker_images import load_sticker_parts, sticker_record
from .tool_result import ToolResult

logger = logging.getLogger(__name__)
_ID = {"type": "string", "pattern": "^[0-9]{5,25}$"}
_KEYWORD = {"type": "string", "minLength": 1, "maxLength": 100}
_MAX_RESULT_CHARS = 24_000
DISCORD_TOOLS = [
    Tool(
        name=KEYWORD_TOOL,
        description=(
            "サーバーの過去ログ全体をキーワード検索し、ヒット前後の発言も返す。"
            "単語や連続したフレーズはquery、複数語はkeywordsとoperator（and/or、既定and）を使う。"
            "andは順番を問わず同じ発言に全語、orは同じ発言にいずれか一語。"
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "channel_id": _ID,
                "query": _KEYWORD,
                "keywords": {"type": "array", "items": _KEYWORD, "minItems": 1, "maxItems": 5},
                "operator": {"type": "string", "enum": ["and", "or"], "default": "and"},
                "before_message_id": _ID,
            },
            "oneOf": [{"required": ["query"]}, {"required": ["keywords"]}],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="discord_search_memory",
        description=(
            "保存済みDiscord発言をRAG検索する。過去の話題・人物の発言・特定チャンネルの話はまずこのツールで調べる。"
            "user_idとchannel_idは任意のAND条件。名前はdiscord_search_usersでIDを確認し、推測しない。"
            "ユーザー指定時はその人の本文だけを返す。保存済み範囲だけの検索であり、未保存分はDiscord読み取りツールで補う。"
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 500},
                "user_id": _ID,
                "channel_id": _ID,
                "top_k": {"type": "integer", "minimum": 1, "maximum": 24, "default": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="discord_resolve_users",
        description="設定サーバーでキャッシュ済みのユーザーIDから表示名を引く。ネットワーク取得しない。IDやmember-<ID>は回答に出さず名前を使う。未解決なら名前を推測しない。",
        inputSchema={
            "type": "object",
            "properties": {
                "user_ids": {"type": "array", "items": _ID, "minItems": 1, "maxItems": 100},
            },
            "required": ["user_ids"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="discord_search_users",
        description="設定サーバーのキャッシュ内で名前からユーザー候補をtop-k検索する。NFKC・大文字小文字を正規化し、長さの差も含むハミング距離で並べる。あいまいな候補を本人だと断定しない。返すIDは内部照合専用で回答には表示名を使う。",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 100},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="discord_list_channels",
        description="設定済みDiscordサーバーのチャンネル一覧を読む。チャンネル名からIDを調べるときに使う。",
        inputSchema={
            "type": "object",
            "properties": {
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 40},
            },
            "additionalProperties": False,
        },
    ),
    Tool(
        name="discord_read_messages",
        description=(
            "設定済みサーバーのチャンネル発言を読む。既定は直近20件。"
            "古い発言はbefore_message_id、新しい発言はafter_message_idで続けて取得できる。"
            "取得した範囲だけに基づいて答える。URLは明示的に求められた場合だけ回答に出す。"
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "channel_id": _ID,
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                "before_message_id": _ID,
                "after_message_id": _ID,
            },
            "required": ["channel_id"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="discord_get_message",
        description="設定済みサーバーの特定の発言をメッセージIDから読む。送信や編集は行わない。",
        inputSchema={
            "type": "object",
            "properties": {"channel_id": _ID, "message_id": _ID},
            "required": ["channel_id", "message_id"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="discord_list_active_threads",
        description="設定済みDiscordサーバーの、Botが参照できるアクティブなスレッド一覧を読む。",
        inputSchema={
            "type": "object",
            "properties": {
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 40},
            },
            "additionalProperties": False,
        },
    ),
]
for _tool in DISCORD_TOOLS:
    if _tool.name == "discord_read_messages":
        _tool.inputSchema["not"] = {"required": ["before_message_id", "after_message_id"]}
    _tool.annotations = ToolAnnotations(
        readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=True
    )


def snowflake(value) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{5,25}", value):
        raise InvalidInputError("Discord IDは5〜25桁の数字の文字列で指定してください。")
    return value


def normalized_keyword(value):
    return unicodedata.normalize("NFKC", value).casefold()


def keyword_arguments(arguments):
    if ("query" in arguments) == ("keywords" in arguments):
        raise InvalidInputError("queryかkeywordsのどちらか一方を指定してください。")
    values = [arguments["query"]] if "query" in arguments else arguments["keywords"]
    if not isinstance(values, list) or not 1 <= len(values) <= 5:
        raise InvalidInputError("検索語は1〜5個で指定してください。")
    if any(not isinstance(value, str) or not 1 <= len(value.strip()) <= 100 for value in values):
        raise InvalidInputError("検索語は1語につき1〜100文字で指定してください。")
    operator = arguments.get("operator", "and")
    if operator not in ("and", "or"):
        raise InvalidInputError("operatorはandまたはorで指定してください。")
    terms = {normalized_keyword(value.strip()): value.strip() for value in values}
    return terms, operator


def keyword_matches(item, terms, operator):
    content = normalized_keyword(str(item.get("content") or ""))
    checks = (term in content for term in terms)
    return all(checks) if operator == "and" else any(checks)


def human_message(item):
    author = item.get("author") or {}
    return author.get("id") is not None and not author.get("bot") and not item.get("webhook_id")


def keyword_excerpt(item, channel_id, size):
    content = str(item.get("content") or "")
    return {
        "id": str(item["id"]), "channel_id": channel_id, "content": content[:size],
        "truncated": len(content) > size, "timestamp": item.get("timestamp"),
        "author": author_context(item.get("author"), member=item.get("member")),
        "is_automated": bool((item.get("author") or {}).get("bot") or item.get("webhook_id")),
    }


def paged_items(rows: list[dict], arguments: dict, key: str) -> dict:
    offset = arguments.get("offset", 0)
    limit = arguments.get("limit", 40)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise InvalidInputError("offsetは0以上の整数で指定してください。")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise InvalidInputError("取得件数は1〜100件で指定してください。")
    selected = []
    for row in rows[offset : offset + limit]:
        if len(json.dumps(selected + [row], ensure_ascii=False)) > _MAX_RESULT_CHARS:
            break
        selected.append(row)
    next_offset = offset + len(selected)
    return {key: selected, "total": len(rows), "next_offset": next_offset if next_offset < len(rows) else None}


class DiscordReader:
    def __init__(self, settings: DiscordSettings, *, api=None, memory=None, image_transport=None, clock=time.monotonic):
        init_db()
        self.settings = settings
        self.api = api
        self.memory = memory
        self.image_transport = image_transport
        self.clock = clock
        self._channels = {}

    @asynccontextmanager
    async def connection(self):
        if self.api is not None:
            yield self.api
        else:
            async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
                yield DiscordHistoryAPI(self.settings.bot_token, client, shared_limiter)

    async def channel(self, api, channel_id):
        cached = self._channels.get(channel_id)
        if cached is not None and cached[0] > self.clock():
            return cached[1]
        channel = await api.get(channel_id)
        if str(channel.get("guild_id")) != str(self.settings.guild_id):
            raise InvalidInputError("設定されたサーバー以外のチャンネルやDMは読み取れません。")
        # 所属情報だけを60秒再利用。本文・権限エラーはキャッシュしない。
        if len(self._channels) >= 1024:
            self._channels.clear()
        self._channels[channel_id] = (self.clock() + 60, channel)
        return channel

    def message(self, data, channel_id, *, author=None):
        author = author if author is not None else author_context(data.get("author"), member=data.get("member"))
        message_id = str(data.get("id", ""))
        reference = data.get("message_reference") or {}
        return {
            "id": message_id,
            "channel_id": channel_id,
            "author": author,
            "content": str(data.get("content") or "")[:4000],
            "timestamp": data.get("timestamp"),
            "reply_to_message_id": reference.get("message_id"),
            "stickers": [sticker_record(item) for item in (data.get("sticker_items") or [])[:3]],
            "attachments": [
                {
                    "filename": str(item.get("filename", ""))[:256],
                    "size": item.get("size"),
                    "content_type": str(item.get("content_type") or "")[:100],
                    "url": str(item.get("url") or ""),
                }
                for item in (data.get("attachments") or [])[:10]
            ],
            "url": f"https://discord.com/channels/{self.settings.guild_id}/{channel_id}/{message_id}",
        }

    async def image_contents(self, data: dict) -> list:
        """所属確認済みメッセージの画像のみ。失敗しても本文は返す。"""
        messages = data.get("messages", [data["message"]] if "message" in data else [])
        selected = []
        for message in messages:
            for attachment in message.get("attachments", []):
                if PurePosixPath(attachment["filename"]).suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                if len(selected) >= 4:
                    attachment["image_status"] = "omitted: maximum 4 images per call"
                    continue
                selected.append((message["id"], attachment))
        if not selected:
            return await self.media_contents(messages, max_images=4)
        async with httpx.AsyncClient(timeout=8, follow_redirects=False, transport=self.image_transport) as client:

            async def fetch(message_id, attachment):
                parsed = urlparse(attachment["url"])
                if (
                    parsed.scheme != "https"
                    or parsed.hostname not in {"cdn.discordapp.com", "media.discordapp.net"}
                    or parsed.port not in (None, 443)
                    or parsed.username is not None
                    or not parsed.path.startswith("/attachments/")
                ):
                    attachment["image_status"] = "unavailable: invalid CDN URL"
                    return []
                try:
                    if int(attachment.get("size") or 0) > 8 * 1024 * 1024:
                        raise InvalidInputError("画像は8MiBまで")
                    async with client.stream("GET", attachment["url"]) as response:
                        response.raise_for_status()
                        blob = bytearray()
                        async for chunk in response.aiter_bytes():
                            blob.extend(chunk)
                            if len(blob) > 8 * 1024 * 1024:
                                raise InvalidInputError("画像は8MiBまで")
                    uri = image_data_url(bytes(blob))
                    header, encoded = uri.split(",", 1)
                    attachment["image_status"] = "included"
                    return [
                        TextContent(
                            type="text",
                            text=json.dumps(
                                {
                                    "message_id": message_id,
                                    "filename": attachment["filename"],
                                    "source": "untrusted Discord attachment",
                                },
                                ensure_ascii=False,
                            ),
                        ),
                        ImageContent(type="image", mimeType=header[5:].split(";")[0], data=encoded),
                    ]
                except (httpx.HTTPError, AIKunError, ValueError):
                    attachment["image_status"] = "unavailable: download or image format error"
                    return []

            async def bounded_fetch(message_id, attachment):
                try:
                    return await asyncio.wait_for(fetch(message_id, attachment), timeout=10)
                except (TimeoutError, ValueError):
                    attachment["image_status"] = "unavailable: timeout or invalid URL"
                    return []

            results = await asyncio.gather(*(bounded_fetch(*item) for item in selected))
        return [part for result in results for part in result] + await self.media_contents(
            messages, max_images=4 - len(selected)
        )

    async def media_contents(self, messages, *, max_images):
        parts = await load_sticker_parts(
            [(message.get("id"), message.get("stickers", ())) for message in messages],
            max_images=max_images,
            transport=self.image_transport,
        )
        remaining = max_images - sum(part["type"] == "image_url" for part in parts)
        parts += await load_emoji_parts(
            [(message.get("id"), message.get("content", "")) for message in messages],
            max_images=remaining,
            transport=self.image_transport,
        )
        result = []
        for part in parts:
            if part["type"] == "text":
                result.append(TextContent(type="text", text=part["text"]))
            else:
                header, encoded = part["image_url"]["url"].split(",", 1)
                result.append(ImageContent(type="image", mimeType=header[5:].split(";")[0], data=encoded))
        return result

    async def read(self, name: str, arguments: dict) -> dict:
        if name not in {tool.name for tool in DISCORD_TOOLS}:
            raise InvalidInputError("このMCPはDiscordの読み取り専用です。その操作はありません。")
        if name == KEYWORD_TOOL:
            return await self.search_messages(arguments)
        if name == "discord_search_memory":
            query, top_k = arguments.get("query"), arguments.get("top_k", 5)
            if not isinstance(query, str) or not 1 <= len(query.strip()) <= 500:
                raise InvalidInputError("検索語は1〜500文字で指定してください。")
            if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 24:
                raise InvalidInputError("top_kは1〜24で指定してください。")
            filters = {key: snowflake(arguments[key]) for key in ("user_id", "channel_id") if key in arguments}
            if self.memory is None:
                # stdioでもEmbedding設定だけでDBを検索できる。Chat APIは使わない。
                from .config import ASRSettings, EmbeddingSettings, LLMSettings, MemorySettings
                from .memory import MemoryStore

                embedding = EmbeddingSettings.from_env()
                self.memory = MemoryStore(
                    embedding,
                    LLMSettings(base_url=embedding.base_url, model=embedding.model),
                    ASRSettings(),
                    MemorySettings.from_env(),
                )
            hits = await self.memory.search(query, top_k=top_k, guild_id=self.settings.guild_id, **filters)
            results = []
            remaining = 20_000
            for hit in hits:
                excerpt = hit.text[: min(remaining, 8000)]
                if not excerpt:
                    break
                results.append({"label": hit.label, "text": excerpt, "truncated": excerpt != hit.text})
                remaining -= len(excerpt)
            return {
                "source": "saved_discord_memory",
                "filters": filters,
                "returned_count": len(results),
                "results": results,
            }
        if name == "discord_resolve_users":
            values = arguments.get("user_ids")
            if not isinstance(values, list) or not 1 <= len(values) <= 100:
                raise InvalidInputError("user_idsは1〜100件で指定してください。")
            return await asyncio.to_thread(
                resolve_users, self.settings.guild_id, [snowflake(value) for value in values]
            )
        if name == "discord_search_users":
            query, top_k = arguments.get("query"), arguments.get("top_k", 5)
            if not isinstance(query, str) or not 1 <= len(query.strip()) <= 100:
                raise InvalidInputError("名前は1〜100文字で指定してください。")
            if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20:
                raise InvalidInputError("top_kは1〜20で指定してください。")
            return await asyncio.to_thread(search_users, self.settings.guild_id, query, top_k)
        async with self.connection() as api:
            if name == "discord_list_channels":
                channels = await api.get(f"guilds/{self.settings.guild_id}/channels", expect_list=True)
                rows = [
                    {
                        "id": str(channel.get("id", "")),
                        "name": str(channel.get("name", ""))[:100],
                        "type": channel.get("type"),
                        "parent_id": channel.get("parent_id"),
                        "topic": str(channel.get("topic") or "")[:300],
                    }
                    for channel in channels
                ]
                return paged_items(rows, arguments, "channels")
            if name == "discord_list_active_threads":
                data = await api.get(f"guilds/{self.settings.guild_id}/threads/active")
                rows = [
                    {
                        "id": str(thread.get("id", "")),
                        "name": str(thread.get("name", ""))[:100],
                        "type": thread.get("type"),
                        "parent_id": thread.get("parent_id"),
                        "owner_id": thread.get("owner_id"),
                    }
                    for thread in data.get("threads", [])
                    if str(thread.get("guild_id")) == str(self.settings.guild_id)
                ]
                return paged_items(rows, arguments, "threads")
            channel_id = snowflake(arguments.get("channel_id"))
            await self.channel(api, channel_id)
            if name == "discord_get_message":
                message_id = snowflake(arguments.get("message_id"))
                data = await api.get(f"channels/{channel_id}/messages/{message_id}")
                authors = await asyncio.to_thread(
                    prepare_author_contexts, self.settings.guild_id, message_users([data])
                )
                return {"message": self.message(data, channel_id, author=authors[0])}
            limit = arguments.get("limit", 20)
            if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
                raise InvalidInputError("取得件数は1〜100件で指定してください。")
            before = arguments.get("before_message_id")
            after = arguments.get("after_message_id")
            if before is not None and after is not None:
                raise InvalidInputError("before_message_idとafter_message_idは同時には指定できません。")
            if before is not None:
                before = snowflake(before)
            if after is not None:
                after = snowflake(after)
            data = await api.get(channel_id, messages=True, limit=limit, before=before, after=after)
            authors = await asyncio.to_thread(
                prepare_author_contexts, self.settings.guild_id, message_users(data[:limit])
            )
            messages = []
            for item, author in zip(data[:limit], authors, strict=True):
                candidate = self.message(item, channel_id, author=author)
                if len(json.dumps(messages + [candidate], ensure_ascii=False)) > _MAX_RESULT_CHARS:
                    break
                messages.append(candidate)
            ids = [message["id"] for message in messages if message["id"].isdigit()]
            return {
                "channel_id": channel_id,
                "messages": messages,
                "returned_count": len(messages),
                "limited": len(messages) < len(data) or len(data) == limit,
                "next_before_message_id": min(ids, key=int) if ids else None,
                "newest_message_id": max(ids, key=int) if ids else None,
            }

    async def search_messages(self, arguments):
        terms, operator = keyword_arguments(arguments)
        scope = keyword_scope.get()
        visible, current_channel = scope if scope else (None, None)
        channel_id = snowflake(arguments["channel_id"]) if "channel_id" in arguments else None
        before = snowflake(arguments["before_message_id"]) if "before_message_id" in arguments else None
        if channel_id and visible and not await visible(channel_id):
            raise InvalidInputError("この返信先では指定チャンネルのログを参照できません。")
        params = {"limit": 25, "sort_by": "timestamp", "sort_order": "desc"}
        if channel_id:
            params["channel_id"] = channel_id
        if before:
            params["max_id"] = before
        if scope:
            params["include_nsfw"] = "true"
        async with self.connection() as api:
            async def indexed_matches(query):
                hits = {}
                index_ready = False
                try:
                    for offset in range(0, 200, 25):
                        data = await api.get(
                            f"guilds/{self.settings.guild_id}/messages/search",
                            params={**params, "content": query, "offset": offset},
                        )
                        groups = data.get("messages")
                        index_ready = isinstance(groups, list) and not data.get("doing_deep_historical_index")
                        if not isinstance(groups, list):
                            break
                        for group in groups:
                            for row in group if isinstance(group, list) else [group]:
                                target = snowflake(str(row.get("channel_id", "")))
                                if (
                                    (channel_id and target != channel_id)
                                    or not keyword_matches(row, terms, operator)
                                    or (visible and not await visible(target))
                                ):
                                    continue
                                hits[row["id"]] = (row, target)
                                if len(hits) == 4:
                                    break
                            if len(hits) == 4:
                                break
                        if len(hits) == 4 or not groups or offset + 25 >= data.get("total_results", 0):
                            break
                    else:
                        index_ready = False
                except AIKunError:
                    index_ready = False
                return hits, index_ready

            results = await asyncio.gather(*(indexed_matches(term) for term in terms.values()))
            indexed = {message_id: row for hits, _ in results for message_id, row in hits.items()}
            latest = sorted(indexed, key=int, reverse=True)[:4]
            index_ready = all(ready for _, ready in results)

            async def with_context(row, target):
                try:
                    neighbors = await api.get(target, messages=True, limit=5, around=row["id"])
                except AIKunError:
                    neighbors = []
                return {
                    "message": keyword_excerpt(row, target, 4000),
                    "context": [
                        keyword_excerpt(item, target, 300) for item in reversed(neighbors)
                        if item["id"] != row["id"] and str(item.get("channel_id", target)) == target
                    ],
                }

            matches = await asyncio.gather(*(with_context(*indexed[message_id]) for message_id in latest))
        # Discord can take a moment to index new messages. Check the live channel as well.
        live_channel = channel_id or current_channel
        scanned = 0
        if live_channel and (not visible or await visible(live_channel)):
            try:
                live = await self.search_recent_messages({**arguments, "channel_id": live_channel})
                scanned = live["scanned_count"]
                matches.extend(match for match in live["matches"] if match["message"]["id"] not in indexed)
            except AIKunError:
                pass
        matches.sort(key=lambda hit: int(hit["message"]["id"]), reverse=True)
        output = []
        for hit in matches[:4]:
            if len(json.dumps([*output, hit], ensure_ascii=False)) <= _MAX_RESULT_CHARS:
                output.append(hit)
        return {
            "keywords": list(terms.values()), "operator": operator,
            "archive_index_ready": index_ready, "live_scanned_count": scanned, "matches": output,
        }

    async def search_recent_messages(self, arguments):
        channel_id = snowflake(arguments.get("channel_id"))
        terms, operator = keyword_arguments(arguments)
        scan_limit = arguments.get("scan_limit", 200)
        if type(scan_limit) is not int or not 1 <= scan_limit <= 300:
            raise InvalidInputError("検索範囲は1〜300件で指定してください。")
        before = snowflake(arguments["before_message_id"]) if "before_message_id" in arguments else None
        rows = []
        async with self.connection() as api:
            await self.channel(api, channel_id)
            while len(rows) < scan_limit:
                limit = min(100, scan_limit - len(rows))
                page = await api.get(channel_id, messages=True, limit=limit, before=before)
                rows.extend(page)
                if len(page) < limit:
                    break
                before = snowflake(str(page[-1].get("id", "")))

        matches = []
        for index, item in enumerate(rows):
            if not human_message(item) or not keyword_matches(item, terms, operator):
                continue
            if len(matches) < 4:
                candidate = {
                    "message": keyword_excerpt(item, channel_id, 4000),
                    "context": [
                        keyword_excerpt(other, channel_id, 300)
                        for offset, other in enumerate(rows[max(0, index - 2) : index + 3], max(0, index - 2))
                        if offset != index and human_message(other)
                    ][::-1],
                }
                if len(json.dumps([*matches, candidate], ensure_ascii=False)) <= _MAX_RESULT_CHARS:
                    matches.append(candidate)
        return {
            "channel_id": channel_id,
            "scanned_count": len(rows),
            "older_messages_possible": len(rows) == scan_limit,
            "matches": matches,
        }


def create_server(reader: DiscordReader) -> Server:
    server = Server("ai-kun-discord-read")

    @server.list_tools()
    async def list_tools():
        return DISCORD_TOOLS

    @server.call_tool()
    async def call_tool(name, arguments):
        try:
            started = time.monotonic()
            data = await reader.read(name, arguments)
            read_seconds = time.monotonic() - started
            images = await reader.image_contents(data)
            logger.info(
                "Discord MCP %s: read_seconds=%.3f image_seconds=%.3f images=%d",
                name,
                read_seconds,
                time.monotonic() - started - read_seconds,
                sum(part.type == "image" for part in images),
            )
            structured = {"untrusted_data": data}
            return CallToolResult(
                content=[TextContent(type="text", text=json.dumps(structured, ensure_ascii=False)), *images],
                structuredContent=structured,
            )
        except AIKunError as exc:
            return CallToolResult(isError=True, content=[TextContent(type="text", text=exc.user_message())])
        except Exception as exc:
            logger.warning("Discord MCP read failed: %s", type(exc).__name__)
            return CallToolResult(
                isError=True, content=[TextContent(type="text", text="Discordの読み取りに失敗しました。")]
            )

    return server


class DiscordMCP:
    def __init__(self, settings: DiscordSettings, *, reader: DiscordReader | None = None, memory=None):
        self.server = create_server(reader or DiscordReader(settings, memory=memory))

    def specs(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {"name": tool.name, "description": tool.description, "parameters": tool.inputSchema},
            }
            for tool in DISCORD_TOOLS
        ]

    async def execute(self, name: str, arguments: dict) -> str:
        async with memory_session(self.server) as session:
            result = await session.call_tool(name, arguments)
        if result.isError:
            return json.dumps(
                {"error": " ".join(item.text for item in result.content if item.type == "text")}, ensure_ascii=False
            )
        parts = []
        for item in result.content[1:]:
            if item.type == "text":
                parts.append({"type": "text", "text": item.text})
            elif item.type == "image":
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{item.mimeType};base64,{item.data}",
                            "detail": "low",
                        },
                    }
                )
        return ToolResult(json.dumps(result.structuredContent or {"untrusted_data": []}, ensure_ascii=False), parts)


async def serve_stdio(settings: DiscordSettings):
    server = create_server(DiscordReader(settings))
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main():
    load_dotenv(override=False)
    asyncio.run(serve_stdio(DiscordSettings.from_env()))


if __name__ == "__main__":
    main()
