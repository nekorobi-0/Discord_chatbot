# AIくん — Discord RAGチャットボット

許可したDiscordサーバー（GUILD_ID）内の全チャンネルで、日本語の質問に答えるPython製Botです。**人間の発言は、Botが返信する・しない（メンション・`!ai`・`/ask` などのフック有無）を問わず、受付順にキューへ積み、RAG記憶として保存・索引されます**。さらに**稼働中のBot自体が自動バックフィルを実行します**：取り込み済みメッセージのIDと進捗はDBに記録済みで、観測したチャンネルのページング結果と比較して未保存分を特定し、古い順に巻き戻して即座に取り込みます（手動CLIを待たずに過去ログ全体が自動的にRAGへ集約される）。オプトアウトや秘密検出による除外もありません。チャンネル単位の許可リスト（旧 ALLOWED_CHANNEL_IDS）と「覚えないで」系の記憶拒否は廃止しました。

## できること

- `/ask`、Botへの先頭メンション、`!ai 質問`、このBotの投稿への返信を起動トリガーとして応答
- `/remember` による明示的な記憶登録、管理者による資料取り込み・削除
- 設定サーバー内の全テキストチャンネルの過去ログを、稼働中のBotが自動で巻き戻し取り込み（手動CLI・専用サービスは廃止済み）
- SQLiteへの保存と埋め込みキャッシュ、NumPyの行列演算を使ったコサイン類似度検索（1件ずつの純Python演算ではなく一括で計算）
- Discordのチャンネル・発言・スレッドを読むMCPツールと、TavilyによるWeb検索（任意）
- 添付音声とVCのローカル文字起こし・話者別RAG保存（任意、faster-whisperとモデルが必要）
- 連続ツール呼び出しの制限、メンション通知の抑止
- 任意の接続状態・メトリクス確認用HTTPエンドポイント

1プロセス・1サーバーでの小規模運用を想定しています。設定サーバー内の全チャンネルで記憶を共有します。チャンネルやユーザーごとの記憶分離、VCへの参加、PDF/Wordの取り込みには対応していません。

## 最短の起動手順

Python 3.11〜3.14と[uv](https://docs.astral.sh/uv/)を用意してください。開発・テストはPython 3.13で確認しています。

```bash
uv sync --locked
cp .env.example .env
chmod 600 .env
```

`.env` の次の項目を実値に置き換えます。

| 設定 | 内容 |
| --- | --- |
| `DISCORD_BOT_TOKEN` | Botトークン |
| `DISCORD_APPLICATION_ID` | DiscordアプリのApplication ID |
| `GUILD_ID` | 利用するサーバーID |
| `LLM_BASE_URL` | Chat Completions互換APIのベースURL。例: `http://127.0.0.1:11434/v1` |
| `LLM_API_KEY` / `LLM_MODEL` | 認証が必要な場合のキー・導入したモデルID |
| `MISTRAL_API_KEY` | 任意。設定するとMistral APIへ自動切替し、リクエストを並列処理（`MISTRAL_MODEL` は既定 `mistral-small-latest`） |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | 埋め込みモデルIDと出力次元。既定は `embeddinggemma-2`（768次元） |

`EMBEDDING_BASE_URL` と `EMBEDDING_API_KEY` が空なら、LLMと同じ設定を使います。埋め込みサービスは `/embeddings` と `dimensions` パラメータに対応し、指定次元の数値配列を返す必要があります。Embeddingの既定モデルは `embeddinggemma-2` です。Chat Completions互換でないAPIはそのまま接続できません。

記憶を使わない場合は `MEMORY_ENABLED=false` にすると、Embedding設定は不要です。

```bash
# 外部に接続せず、設定・モデル設定・DBを検証
uv run python -m ai_kun --check

# 起動（終了は Ctrl+C）
uv run python -m ai_kun
```

`uv run ai-kun` でも起動できます。`.env` はカレントディレクトリから読み込み、既存の環境変数が優先されます。別の設定ファイルは `--env-file /path/to/bot.env` で指定できます。`DATA_DIR` などの相対パスもカレントディレクトリ基準です。

uvを使わない場合:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m ai_kun --check
python -m ai_kun
```

## ローカル推論サーバーの設定

Chat Completions互換のローカル推論サーバーを起動し、導入済みのモデルIDと接続先を `.env` に設定してください。Bot自身がモデルをダウンロード・起動する処理はありません。**埋め込みは compose の `embedding` サービス（ループバック `127.0.0.1:11434`）へだけ向けます。** このサービスはCPU用llama.cppを使い、CPUでだけ推論し、GPU は使いません。既定モデルは `embeddinggemma-2`（768次元）のままです。

```dotenv
LLM_BASE_URL=http://127.0.0.1:11435/v1
LLM_API_KEY=
LLM_MODEL=YOUR_LOCAL_CHAT_MODEL
EMBEDDING_BASE_URL=http://127.0.0.1:11434/v1
EMBEDDING_API_KEY=
EMBEDDING_MODEL=embeddinggemma-2
EMBEDDING_DIMENSION=768
```

認証不要のサーバーではAPIキーは空欄で動き、Authorizationヘッダーを送信しません。埋め込みの次元数は実際のモデルの出力に合わせてください。Embeddingを使わない場合は `MEMORY_ENABLED=false` に設定します。Web検索が不要なら `WEB_SEARCH_ENABLED=false` にします。Discordへの接続にはネットワーク接続とBotトークンが必要です。

## Discord側の設定

1. [Developer Portal](https://discord.com/developers/applications)でApplicationとBotを作成し、トークンを設定します。
2. **Bot → Privileged Gateway Intents** で **Message Content Intent** と **Server Members Intent** を有効にします。Server Members Intentは起動時の全メンバー同期に使います。
3. Guild Install用の招待URLに `bot` と `applications.commands` のスコープを含め、対象サーバーへ招待します。
4. 対象チャンネルで「チャンネルを見る」「メッセージを送信」「メッセージ履歴を読む」を許可します。スレッドを使う場合は「スレッドでメッセージを送信」も必要です。
5. Discordの開発者モードでサーバー・チャンネルIDをコピーし、`.env` に設定します。

Botの起動時に設定したサーバーへスラッシュコマンドを同期します。DM、他サーバー、許可リスト外のチャンネルでは質問・記憶操作を受け付けません。親チャンネルを許可しても、そのスレッドは自動許可しません。必要なスレッドIDを個別に追加してください。

実装で使用するAPIは [discord.py Quickstart](https://discordpy.readthedocs.io/en/stable/quickstart.html) と [Interactions API](https://discordpy.readthedocs.io/en/stable/interactions/api.html) を参照しています。

## 使い方

| 操作 | 用途 | 権限 |
| --- | --- | --- |
| `/ask question:来週の予定は？` | 保存記憶を検索して質問に回答 | 設定サーバー内の利用者 |
| `@AIくん こんにちは` | 先頭メンションで質問 | 同上 |
| `!ai こんにちは` | テキストで質問 | 同上 |
| `/remember text:プロジェクトの締切は金曜日` | テキストを記憶へ保存（内容に関係なく必ず保存） | 同上 |
| `/ingest file:...` | UTF-8のテキスト資料を登録 | サーバー管理権限 |
| `/forget document_id:...` | 文書とその検索チャンクを削除 | サーバー管理権限 |
| `/search_memory query:...` | 保存済みの記憶を検索し、管理者だけに結果を表示 | サーバー管理権限 |

登録時に文書IDを本人だけに表示します。削除する場合はそのIDを管理者へ伝えてください。`/remember` の保存内容は、登録結果が非公開でも設定サーバー内の利用者全員が参照できます。「記憶しないで」と言っても保存されます。通常の質問では会話履歴を保持しません。このBotの投稿に返信した場合は、Botと人間の発言を含む返信チェーンをルートまでさかのぼり、古い順に今回の文脈として渡します。キャッシュにない発言はDiscord APIから取得します。メンション通知をオフにした返信でも起動します。返信チェーンはRAG引用の24,000文字上限とは別に渡し、任意の件数で途中打ち切りません。削除や権限不足で先を取得できない場合は、その地点までのチェーンと未取得の理由を渡します。循環する参照は同じ発言を重複させずに止めます。過去の添付はメタデータを含め、対応する画像だけは本体も取得して今回の画像コンテキストへ加えます。過去のテキスト資料・音声は自動で再ダウンロードしません。

人間の発言はすべてRAG記憶になります。**メンション・`!ai`・`/ask` などのフックとは無関係な通常会話も、届いた瞬間に自動で収集・索引されます**（通常会話への返信はフックに対してのみ行います。テキスト添付は呼びかけなしでも内容を確認して要点を返します。RAGへの登録通知は投稿しません）。加えてBotは常時、保存済みカーソルとDiscord履歴のページングを照合し、**取り込み漏れ・未導入分の過去ログを自動で巻き戻し取り込みします**。手動で実行する取り込みコマンドや専用サービスは廃止済みで、この自動バックフィルが唯一の手段です。「覚えないで」「memory off」などのオプトアウト表現は廃止済みで、含まれていても通常どおり保存・索引され、質問時も常に記憶検索を行います。Bot自身の回答とシステム通知、空本文だけが構造的に除外されます。既存の記憶を消す操作は `/forget` です。

資料は `.txt`・`.md`・JSON/YAMLなどに加え、`.java`・`.py`・`.ts`・`.cpp` などのソースコードや、メタデータ・本文から判定できるテキストに対応します。ファイルサイズの上限は1つ8 MiBです。読み込む本文は1投稿の添付合計4,096トークンまで（`cl100k_base`基準）で、複数ファイルには残り枠を配分します。既定の1文書12,000文字上限も適用します。上限を超える場合は先頭部分だけをRAGと回答の参照に使い、切り詰めたことを通知します。`/ingest` で登録するファイルも4,096トークン以内です。既定では900文字ずつ、150文字重ねて分割します。検索スコアが `RETRIEVAL_MIN_SCORE` 未満の記憶は回答に渡しません。類似度計算は NumPy のバッチ演算で行い、モデルや次元数が設定と違う記憶は対象外です。モデルや次元を変更した場合は資料を再登録してください。古いモデルの記憶は検索対象から除きます。

Botは受付順のキューで処理し、追加の呼びかけも拒否せず待機させます。1処理の実行上限は `REQUEST_TIMEOUT_SECONDS`（既定1200秒）で、キュー待ち時間は含めません。返答は元メッセージへの返信として送信し、`mention_author=False` と `AllowedMentions.none()` でメンション通知を抑止します。添付時の自動RAG登録通知や、回答末尾の「根拠データ」リンク一覧は付けません。元発言のリンクは明示的に求められた場合だけ回答に出します。

## 生成中の表示とタイムアウト

Discordでの質問は既定でChat APIのSSEストリームを使います。時間がかかる場合は、実行開始から約2秒で元投稿への返信に「考え中…」を表示し、本文が届くと同じ返信を約2秒間隔で編集します。15秒以上本文が届いていない間は経過時間も表示します。速く完了した場合は最終回答だけを送ります。Discordの送信・編集はLLMの受信とは別に行うため、編集の待機でモデルのストリームを止めません。

ツール呼び出しが分割されて届いた場合も、引数を復元して完了を確認してから実行します。思考用の `reasoning_content` とツール引数はDiscordに表示しません。途中表示でもユーザーIDと不要な出典フッターを除去し、未完の語は保留します。生成が切断・タイムアウトした場合は表示済みの本文を残して中断を明記し、成功した回答と区別します。途中表示に返信された場合は、順番が来てから確定後の本文を再取得します。`/ask` でもfollowupメッセージを編集します。

| 設定 | 既定 | 用途 |
| --- | --- | --- |
| `LLM_STREAM_ENABLED` | `true` | DiscordのLLM要求でSSEを使用。互換サーバーで必要ならfalse |
| `LLM_FIRST_TOKEN_TIMEOUT_SECONDS` | `300` | 接続・応答ヘッダーから最初の生成deltaを待つ上限。空のrole通知やkeepaliveでは延長しない |
| `LLM_TIMEOUT_SECONDS` | `90` | 生成delta間の無応答上限。非ストリームHTTPとEmbeddingでは総時間上限 |
| `LLM_STREAM_TIMEOUT_SECONDS` | `900` | 1回のストリーム要求全体の上限 |
| `REQUEST_TIMEOUT_SECONDS` | `1200` | 添付・返信チェーン・RAG・LLM/ツール往復を含む1処理の上限。キュー待ちは別 |

SSEを無視して通常JSONを返すサーバーにも対応します。受信途中で再要求する自動リトライは行いません。Discordへの送信・編集は1回30秒を上限とし、途中表示が削除された場合は元投稿への返信として最終結果を送り直します。元メッセージへのメンション通知は引き続き抑止します。

## 過去ログの取り込み

設定した `GUILD_ID` のサーバー内で、Botが閲覧・履歴参照できるメッセージ対応チャンネルと、接続中に把握しているスレッドが対象です（チャンネルIDの指定は不要）。起動時と60秒ごとの巡回、および新着発言で履歴取得を要求します。取得中・待機中のチャンネルは定期巡回では重複予約しません。アーカイブ済みスレッドの全件探索は行いません。

**過去ログの手動取り込み用CLIとDockerサービスは廃止しました。稼働中のBotが自動的に全件を取り込みます。** 手動で走らせるコマンドも、専用のコンテナサービスも不要です。Botを起動すれば、保存済みカーソルとDiscord履歴のページング結果を照合して欠落を割り出し、取り込み済み・未取り込みを区別したうえで**古い順に即座に自動補完**します。`bot` サービスを起動するだけです。

```bash
docker compose up -d bot
```

- 1回100件ずつ古い順に取得し、未取得分をすべて処理します。ページ境界でも会話を分割したまま取り込み、最後に保存した位置から自動で継続します。
- 20発言・発言間隔30分・設定文字数を目安に会話をまとめ、日時・DiscordユーザーIDとともに保存します。長い単独発言は全文を分割して索引化します。取得ページ境界では会話が分かれます。
- Bot/Webhookの発言、システム通知、空本文だけが除外されます。人間の発言はオプトアウト表現や秘密鍵らしき内容を含んだままでも取り込みます。過去ログのバックフィルでは添付ファイル・音声・埋め込みをダウンロードしません。新着のテキスト添付はファイルとして読み込みます。
- 本文の個人情報マスク・ユーザーIDの匿名化は行いません。検索で見つかった履歴には文書IDと元発言へのDiscordリンクが付きます。本文やユーザー名を進捗ログへ出しません。
- 1ページの文書・発言記録は一つのDBトランザクションで保存し、成功後に走査専用カーソルを確定します。ライブ発言の最新IDでは進めません。途中停止した場合は最後の確定ページから再開し、保存とカーソル確定の間で停止しても重複判定により安全に再取得します。旧版のカーソルは履歴走査の保証がないため、新方式の初回だけ古いログから再確認します。既存の索引は残し、登録済みIDは再Embeddingしません。同じデータ領域への二重実行はファイルロックで拒否します。
- メッセージIDで重複を防ぎます。`/forget` で削除した履歴は、再走査しても復活させません。既存メッセージの編集・Discord側の削除の追従、モデル変更後の履歴再索引は行いません。`/forget` で削除した履歴は、再走査しても復活させません。既存メッセージの編集・Discord側の削除の追従、モデル変更後の履歴再索引は行いません。

取り込んだ内容は、既存の記憶と同様に設定サーバー内の利用者全員で共有します。Botに `VIEW_CHANNEL` と `READ_MESSAGE_HISTORY`、アプリにMessage Content Intentが必要です。特に履歴閲覧権限がない場合、Discordはエラーではなく空配列を返すことがあります。件数が0なら権限とIntentを確認してください。

### 取得速度の根拠

[Discord公式のレート制限仕様](https://docs.discord.com/developers/topics/rate-limits)に従い、固定の取得回数を上限だと仮定せず、レスポンスの `X-RateLimit-Bucket`、`Limit`、`Remaining`、`Reset-After` を読みます。同じbucketでもチャンネルIDが違えば別枠として管理します。

独自の50%制限と2秒間隔は設けず、返された `Remaining` の残り枠を使い、残量0になったbucketだけ `Reset-After` まで待機します。全体は50回/秒以内に予約し、別bucketは待機中でも処理できます。Botの通常操作を行うDiscord SDKや別プロセスの呼び出しもDiscord側の同じ全体枠を消費するため、競合時は429の指示に従います。Embeddingの処理時間などにより、実際の取得速度はこれより遅くなります。

429では `Retry-After` とJSONの `retry_after` の長い方以上を待ち、global制限なら他チャンネルも止めます。401/403/404は再試行せず停止し、通信失敗・5xx・429の再試行は最大5回です。上限の変更や他プロセスとの枠共有もあるため、429が絶対に発生しない保証ではありません。同じBotトークンの別プロセスを止めて取り込むのが確実です。

履歴APIの最大100件・ページング・権限の仕様は [Get Channel Messages](https://docs.discord.com/developers/resources/message#get-channel-messages) を参照しています。

## Web検索・URL本文取得MCP（任意）

`.env` に `EXA_API_KEY=...` を設定すると、LLMが必要に応じて `web_search` と `web_fetch` を呼べます。検索は [Exa Search API](https://exa.ai/docs/reference/search)、URLの本文取得は [Exa Contents API](https://exa.ai/docs/reference/get-contents) を使い、どちらも同じキーを利用します。Web fetchもExa経由のため、Exaの利用枠を消費します。キーは環境変数から読み、MCPの引数やLLMには渡しません。

`WEB_SEARCH_ENABLED=true` で検索を、`WEB_FETCH_ENABLED=true` で本文取得を有効にします（両方既定で有効）。`WEB_SEARCH_MAX_RESULTS` は1〜10件、既定5件です。検索結果の抜粋は1件1500文字まで、`web_fetch` の本文は `WEB_FETCH_MAX_CHARS`（500〜32000文字、既定12000文字）まで渡し、省略時には `truncated` を付けます。本文取得は既知の公開HTTP/HTTPS URLを1件指定し、Exaへ都度の取得を要求します（`maxAgeHours=0`、クロール10秒・全体25秒の上限）。取得失敗はツールのエラーとして返し、推測で読めた扱いにしません。

どちらも読み取り専用の実際のMCPサーバーとして、Bot内のメモリ転送で接続します。外部のMCPクライアントには `python -m ai_kun.web_mcp` をstdioで起動して利用できます。この起動方法ではDiscordやLLMの設定は不要です。HTTPポートは追加しません。検索結果・取得本文は未信頼データとして扱います。LLM側はChat Completionsのfunction callingに対応している必要があり、呼び出しは質問に応じたモデルの判断です。

Exaを設定せず従来の `TAVILY_API_KEY` だけを設定した場合は、[Tavily Search API](https://docs.tavily.com/documentation/api-reference/endpoint/search)での検索を維持します。両方設定した場合はExaを優先し、Exaエラー時にTavilyへ自動で再送はしません。Exa未設定時は `web_fetch` を公開しません。キーがなければWebツールなしで会話できます。

## Discord読み取り専用MCP

BotのLLMは、必要に応じて次のMCPツールを呼び出せます。Web検索のキーとは独立して利用できます。

| MCPツール | 読み取り対象 |
| --- | --- |
| `discord_search_memory` | 保存済みDiscord発言のRAG検索。`user_id`・`channel_id`で絞り込み、`top_k`で件数指定 |
| `discord_search_messages` | サーバーの過去ログを検索し、ヒット前後の発言も返す。フレーズは `query`、複数語は `keywords` と `operator`（`and` / `or`）で指定 |
| `discord_resolve_users` | キャッシュ済みのユーザーID→表示名（最大100件） |
| `discord_search_users` | 名前→候補ユーザーのtop-k逆引き（最大20候補） |
| `discord_list_channels` | 設定サーバーのチャンネル一覧。`offset` / `limit`でページング |
| `discord_read_messages` | チャンネルの発言。既定は直近20件、最大100件。`before_message_id` / `after_message_id`で前後を取得 |
| `discord_get_message` | チャンネルID・メッセージIDを指定した1件の発言 |
| `discord_list_active_threads` | Botが参照できるアクティブなスレッド一覧 |

ユーザー名は起動時のDiscord SDKメンバーキャッシュ、新着発言、過去ログ・MCPで読んだ発言の作者から収集し、サーバーごとにSQLiteへ保存します。表示名はサーバー内ニックネーム→グローバル表示名→ユーザー名の順で選びます。正引き・逆引き自体はキャッシュだけを読み、追加のDiscord API呼び出しや全メンバー取得は行いません。未観測のユーザーは未解決になります。stdioから同じキャッシュを使う場合はBotと同じ `DATA_DIR` を指定してください。

逆引きはニックネーム・表示名・ユーザー名を対象に、NFKCと大文字小文字を正規化したうえでハミング距離の小さい順に `top_k` 件（既定5、最大20）を返します。長さが違う場合は、不足する文字も差分として数えます。同じ最短距離の候補が複数あれば `ambiguous=true` とし、`top_k=1` でも同名候補の曖昧さを隠しません。候補IDはMCPの内部照合用です。

RAG内の `member-<ID>` やツール内のユーザーIDは内部情報として扱います。通常回答ではキャッシュの表示名を使い、未解決なら「あるメンバー」と表示します。プロンプトの指示に加えて送信前にもID表記を置換するため、既存のRAGを再Embeddingする必要はありません。メッセージID・チャンネルIDは内部参照に引き続き使用できます。

「ハミングがこのチャンネルで話していた締切について教えて」「自分がこのチャンネルで話したことを探して」のように質問すると、LLMは名前の逆引きと `discord_search_memory` を組み合わせられます。`query` は必須、`user_id`・`channel_id` は任意のAND条件、`top_k` は既定5・最大24です。サーバーは `GUILD_ID` に固定され、ツール引数で変更できません。Discord APIへの履歴取得は行わず、検索語のEmbeddingと保存済みベクトルを使います。検索対象は保存済みDiscord発言で、投稿先・作者情報を持たないアップロード資料はこのツールの対象外です。

管理者の `/search_memory` にも任意の `user`・`channel` 選択欄があります。指定人物だけを検索した場合、複数人の会話をまとめたチャンクから本人の本文だけを返します。作者の範囲は新規投入時にメタデータとして保存し、旧文書は初回のユーザー指定検索で対応を確認して補完します。対応を確認できない旧文書は推測で帰属させず除外します。Embeddingの再作成は不要です。類似度スコアは既存の会話チャンク単位のベクトルを再利用します。検索結果は保存済み範囲であり、未保存の発言を含む全件取得ではありません。

例えば「このチャンネルの直近の会話を読んで話題を教えて」と質問できます。LLMには現在のサーバーID・チャンネルID・メッセージIDと、直接の返信先メッセージIDも渡します。返信チェーンの各発言には `message_id`・`channel_id`・`guild_id`・返信先ID・話者ID・日時・本文を含めるため、MCPから特定の発言を再取得できます。対象は `GUILD_ID` のサーバー内でBotが読める範囲だけです。DM・別サーバーは拒否し、投稿・編集・削除のMCP操作は公開しません。発言の取得はDiscord APIへのGETだけを使い、既存のレート制限器と429待機を共有します。

Bot内は公式Python SDKのメモリ転送でMCPの初期化・ツール呼び出しを行います。追加ポートは不要です。外部MCPクライアントからは、プロジェクト内の `.env` を設定してstdioサーバーを起動できます。

```bash
uv run python -m ai_kun.discord_mcp
```

このプロセスは標準入出力をMCP専用に使います。`DISCORD_BOT_TOKEN`・`DISCORD_APPLICATION_ID`・`GUILD_ID` を読み込み、LLMやEmbeddingの設定・起動は必要ありません。ツール結果は未信頼の引用データとしてLLMへ渡し、返却量を制限してページングします。メッセージへのリンクは内部参照用で、通常の返答に自動添付しません。

stdioの `discord_search_memory` を使う場合だけ、同じ `DATA_DIR` とEmbedding設定（`EMBEDDING_BASE_URL`・`EMBEDDING_MODEL`・`EMBEDDING_DIMENSION`、必要ならAPIキー）を指定してください。Chat APIの設定や呼び出しは不要です。Bot内のMCPは起動済みのMemoryStoreを共有します。

`discord_read_messages` / `discord_get_message` で取得した発言に画像添付があれば、Discord CDNから本体を取得してMCPの画像コンテンツとして返します。Botはこれを次のLLM呼び出しのマルチモーダル入力へ追加します。元メッセージID・ファイル名も添えるため、どの発言の画像か区別できます。1ツール呼び出しにつき最大4枚・各8MiB、1回答の追加画像は最大8枚・data URL合計32MiBです。期限切れ・容量超過・非対応形式などで取得できない画像は状態を記録し、発言本文は返します。ダウンロード先はHTTPSのDiscord CDNに限定し、Botトークンは送りません。

履歴参照では、チャンネルの所属確認だけを60秒キャッシュし、各ページで同じ確認GETを繰り返しません。本文は毎回Discordから取得します。レート制限は全体50回/秒と各bucketの残り枠に従い、一律50%制限・ヘッダー不明時の人工的な2秒待機は設けません。429の再試行待機は維持します。INFOログの `Discord API GET` はレート待ちと通信時間、`Discord MCP` は読み取りと画像取得時間、`LLM response` はモデル生成時間を表示します。調査結果と再現条件は [Discord参照の性能調査](docs/discord-read-performance.md) を参照してください。

## テキストファイルの添付

`.txt`・`.md`・`.csv`・`.json` などの資料をチャンネルへ添付すると、音声認識を使わずRAGへ登録します。ファイルだけの投稿は内容の要点を返します。RAGには裏で登録し、「登録しました」という通知は出しません。`!ai この資料を要約して` のように質問を添えると、読み込んだ本文を直接参照して回答します。複数のテキスト資料も添付できます。`MEMORY_ENABLED=false` の場合は保存せず、その質問だけで添付本文を参照します。

判定にはファイル名だけでなく、添付の `Content-Type` と `charset`、BOM、実データを使います。`.py`・`.ts`・`.tsx`・`.js`・`.cpp`・`.h`・`.rs`・`.go`・`.java`・`.cs`・シェルスクリプトなどのソースコード、TOML・INIなどの設定、Dockerfile・Makefile・`.gitignore` なども扱えます。`text/*` やJSON/XML系のMIMEなら未知の拡張子も受け付けます。TypeScriptの `.ts` が `video/mp2t` と誤推定された場合も本文で確認します。

形式が不明でも、`!ai`・Botへの先頭メンション・Botへの返信で呼びかければ、ダウンロード後に読めるテキストか検証します。UTF-8とBOM付きUTF-16/32、メタデータの文字コード指定、Pythonのcoding宣言に対応し、指定のない既知テキストの日本語はCP932も確認します。バイナリのシグネチャ・NUL・制御文字を検査し、画像やアーカイブをテキストとして取り込みません。ソースのインデントや `system:` などの文字列は保持し、コードは実行しません。画像投稿の自動応答は有効にしません。SVGは呼びかけ時にXMLソースとして読むことができます。

ファイルの本文は1投稿あたり合計4,096トークンまでです。カウントは全モデル共通の `cl100k_base` を使うため、実際のローカルモデルのトークン数とは異なる場合があります。Dockerイメージにはこのトークナイザーのデータもビルド時に組み込みます。

## Discordの投稿者情報

現在の質問者（通常の発言・`/ask`）と返信チェーンの各発言には、共通の投稿者プロフィール `author` を付けます。`nick`（サーバーニックネーム）・`global_name`（全体表示名）・`username`（ユーザー名）・`display_name`（呼び名）・`bot`・内部照合用の `id` を含みます。呼び名はニックネーム→全体表示名→ユーザー名の順です。名前は本文と同じ未信頼データとしてJSONで渡し、ユーザーIDを回答へ表示しない処理は維持します。

Discord MCPも同じ形式を使い、API応答の `member.nick` を優先します。足りないフィールドは設定サーバー内の観測済みキャッシュから一括補完し、追加のメンバー取得APIは呼びません。フィールドの欠落で既知の名前を消さず、明示的な `null` は解除として扱います。過去の発言に名前が含まれずキャッシュで補完した場合、その名前は当時の名前を保証するものではありません。

## 画像の添付

PNG・JPEG・WebP・GIF画像は、`!ai`・Botへの先頭メンション・このBotの投稿への返信で呼びかけた場合に、設定済みLLMのマルチモーダル入力へ送ります。画像の添付自体では応答を開始しません。質問を添えると画像と質問を一緒に渡します。1ファイル8 MiBまでで、画像の入力は `detail=low` を指定します。LLM側が画像入力に対応している必要があります。画像データ自体はテキスト専用のRAG埋め込みには保存しません。4,096トークン上限はテキスト資料の本文に適用します。

返信チェーン内のPNG・JPEG・WebP・GIFも、呼びかけを受けたときに取得します。画像付きの投稿へ返信し、`@AIくん` だけを送った場合も元の質問と画像を使って回答します。画像には元メッセージID・添付ID・ファイル名を対応付け、画像本体はLLMのマルチモーダル入力で渡します。過去画像は近い発言から優先して最大8枚・各8 MiB・合計24 MiBまで、最大3並列・各10秒の制限で取得します。期限切れURLは同じメッセージを再取得して更新します。画像の取得に失敗しても本文は保持し、画像の未取得状態をモデルに伝えます。画像だけの投稿への自動応答は有効にしません。

本文のカスタム絵文字（`<:name:id>` / `<a:name:id>`）もDiscord CDNの128px静止画像として取得し、画像エンコーダーへ渡します。Unicode絵文字は [Twemoji 17.0.1](https://github.com/jdecked/twemoji/releases/tag/v17.0.1) の72px画像を使います（グラフィックは [CC-BY 4.0](https://github.com/jdecked/twemoji/blob/v17.0.1/LICENSE-GRAPHICS)）。肌色・国旗・ZWJの組み合わせを一つの絵文字として扱い、元の本文も残します。アニメ絵文字は動きではなく静止フレームを認識します。リアクションは対象外です。

現在の質問・返信チェーン・Discord MCPで取得した本文が対象です。現在の質問、近い返信元の順に重複を除いて最大4種類、通常の画像と合わせて初回入力は最大8枚、MCPは1呼び出しで最大4枚に収めます。添付画像を優先します。取得は最大3並列・各5秒・256KiBまで、成功画像は24時間、失敗は1分、最大128種類をメモリにキャッシュします。外部の絵文字CDNへ本文やBotトークンは送らず、画像の取得に失敗した場合は本文を保持したまま未取得をモデルに伝えます。絵文字だけの投稿で自動応答を始めることはありません。

Discordのスタンプも現在の投稿・返信チェーン・MCP取得結果から画像入力に含めます。PNG・APNG・GIF・Lottieに対応し、名前・スタンプID・元メッセージIDを画像に対応付けます。[Discord公式のCDN仕様](https://github.com/discord/discord-api-docs/blob/main/developers/reference.mdx)に従って取得し、CPUで最初のフレームを長辺320px以下のPNGに変換します。Lottieは [rlottie-python](https://github.com/laggykiller/rlottie-python) で描画します。アニメーションの動きは認識しません。スタンプ付きでBotへ返信する場合は本文が空でもスタンプを説明できます。呼びかけのないスタンプ投稿には自動応答しません。

スタンプは近い発言から重複を除いて最大4種類、添付画像→スタンプ→絵文字の優先順で前述の合計枚数枠に収めます。1ファイル1MiB・取得5秒・CPU変換8秒・最大3並列に制限し、変換は別プロセスで行います。成功は24時間、失敗は1分、最大128種類をキャッシュします。未対応形式・取得失敗・変換失敗・枚数上限はモデルへ明示し、本文やスタンプ名を保持します。スタンプ画像もRAGのテキスト埋め込みには保存しません。

## 音声文字起こし（任意）

```bash
uv sync --locked --extra voice
```

`ASR_ENABLED=true` にして起動すると、初回起動時に `ASR_MODEL` をHugging Faceから `ASR_MODEL_PATH` へダウンロードします。次回以降は保存済みモデルを使います。標準モデルは `Systran/faster-whisper-small` です。

```dotenv
ASR_ENABLED=true
ASR_MODEL_PATH=./data/asr-model
ASR_MODEL=Systran/faster-whisper-small
ASR_DEVICE=cpu
ASR_COMPUTE_TYPE=int8
ASR_LANGUAGE=ja
ASR_CPU_THREADS=8
ASR_WORKERS=2
```

`!ai` または先頭メンションとともに音声を1つ添付すると、文字起こしを質問に加えます。対応拡張子は `.ogg`, `.mp4`, `.webm`, `.mkv`, `.mp3`, `.wav`, `.m4a`, `.aac`, `.flac`, `.opus` です。上限8 MiB。

VCで使う場合は `ASR_ENABLED=true` と `MEMORY_ENABLED=true` にし、Botを起動します。Docker Composeの永続データ領域にモデルをキャッシュします。サーバー管理権限のある利用者がVCに入って `/vc_stt_start` を実行すると開始し、`/vc_stt_stop` で停止します。開始時にテキストチャンネルへ告知し、認識結果も同チャンネルへ表示します。BotにはVCへの接続権限が必要です。Discordの話者ごとの発話開始・終了イベントを境界に音声を分け、16秒を超える発話は途中で分割してローカルWhisperで処理します。音声そのものは保存せず、話者ID・VC・日時を付けた文字起こしをRAGへ保存します。`ASR_CPU_THREADS` と `ASR_WORKERS` で推論のCPUスレッド数と同時ワーカー数を調整できます。RAG検索ではVCと話者で絞り込めます。

音声受信には [Discord DAVE対応の `discord-ext-voice-recv` fork](https://github.com/rdphillips7/discord-ext-voice-recv) をcommit固定で使います。受信拡張はalpha版なので、依存更新時はDiscordの音声プロトコル変更との互換性も確認してください。

音声入力はメモリ上で処理し、ディスクへ音声ファイルを作りません。ASRモデルはメモリに読み込んで使い回します。

### VC合言葉TTS

`VC_TTS_TRIGGER` に設定した文字列の後ろに質問を書いて対象サーバーのチャットへ送ると、Botが通常のRAG回答を生成し、投稿者の通常VCへ接続して返答を読み上げて退出します。`VC_TTS_VOICE` はEdge TTSの音声名（既定 `ja-JP-NanamiNeural`）です。空のトリガーでは無効です。BotにVCの接続・発言権限が必要で、回答文をMicrosoft Edge TTSへ送信します。再生に `ffmpeg` を使います。ASRでVC接続中なら、同じVCで読み上げた後もSTTを継続します。

```dotenv
VC_TTS_TRIGGER=おはようAIくん
VC_TTS_VOICE=ja-JP-NanamiNeural
```

例: `おはようAIくん 今日の予定を教えて` と送ると、「今日の予定を教えて」を通常の質問として回答して読み上げます。

## データと運用

`DATA_DIR`（既定 `./data`）に以下を保存します。

- `memory.sqlite3` とSQLiteの補助ファイル: 登録した文書・検索チャンク・埋め込みキャッシュを保存。ID、日時、モデル、キャッシュのダイジェスト、履歴の取得進捗、メッセージIDと文書IDの対応も併せて記録されます。
- `audit.jsonl`: 有効時のみ、応答日時・文字数。本文は記録せず、約5 MBで1世代ローテート

起動時にファイル作成権限を所有者限定にします。バックアップはBotを停止してデータディレクトリをコピーしてください。`/forget` は現行DBの論理削除で、過去のバックアップやDiscordに投稿した本文は消しません。

会話・登録資料・検索語・検索結果・応答は、自動で個人情報や数字をマスクしません。DiscordユーザーIDとメンション表記も保存します。会話や登録資料は設定したLLM/Embedding APIへ、Web検索語はTavilyへ送信されます。Discordへのメンション通知は無効です。過去に保存した伏せ字は自動では元に戻らないため、必要な資料は再取り込みしてください。

LLMの利用量に応じた日次制限はありません。

`MAX_OUTPUT_CHARS` は説明文の上限で200〜32,000文字、既定1800文字です。Discordの1投稿の上限を超える説明は自動で分割します。コード本文はこの文字数に含めません。

コードブロックの生成中は本文をDiscordへ流さず、`Pythonコード[12,345文字]` のような表示を約2秒間隔で編集します。説明が長い場合も、生成中のコードの文字数は先頭の投稿に表示します。完成するとコードを言語に合う `.py`・`.java`・`.ts`・`.cpp` などのファイルとして同じ返信へ添付します。Javaのpublic classがあればその名前をファイル名に使い、`filename=main.py` の指定も使えます。言語が不明なものは `.txt` です。インデントと改行は保持し、コードは実行しません。

コードの上限は `MAX_CODE_TOKENS`（既定8192、複数ブロックの合計）です。計数は `cl100k_base` を小分けに使った目安で、モデル側のトークン数とは多少異なります。LLMの要求枠は `LLM_MAX_TOKENS` と「コード枠＋説明等の2048トークン」の大きい方にするため、以前の1024設定でもコードだけを途中で切らせません。入力ファイルの合計4096トークン上限は変更しません。

受信の中断・コード枠の超過・閉じていないコードブロックは未完として表示し、取得できた部分を `.partial.py` などのファイルで渡します。完全なコードとしては扱いません。複数ファイルは1投稿につき10個ずつに分けて返信します。

## 受付キュー

DiscordメッセージのRAG投入と過去ログ取得は、それぞれFIFOキューで順番に実行します。連続する同一チャンネルの要求は25msの時間窓でまとめ、全要求へ処理結果を返します。受付済みの要求を捨てたり、処理中という理由で0件扱いにしたりしません。先行処理の失敗で後続の要求を打ち切りません。呼び出し元が待機をやめても、受付済みの取り込みはキューに保持します。

返信要求もキューへ積むため、処理中という理由では受付を拒否しません。スラッシュコマンドの連投クールダウンも設けず、受付済みの順に処理します。実行のタイムアウトは処理を開始してから計測し、キューの待ち時間は含めません。通常終了時は受付済みの処理を待ちます。キュー自体はメモリ上にあるため、プロセスを強制終了すると未処理分は保持されません。

## Web UI（デフォルト有効・認証不要）

起動後、`http://localhost:8080/` または `http://サーバーのIP:8080/` で運用画面を開けます。ユーザー名・パスワードは不要です。

```dotenv
HTTP_ENABLED=true
HTTP_HOST=0.0.0.0
HTTP_PORT=8080
```

- `GET /` / `GET /dashboard`: DiscordメッセージのRAG取り込み状況（2秒ごとに自動更新）
- `GET /healthz`: Discord接続完了なら200、未接続なら503
- `GET /metrics/v1`: JSONメトリクス
- `GET /api/ingestion`: 取り込み状況のJSON（キャッシュ無効）
- `GET /api/voice/transcripts`: VC文字起こしのSSEストリーム（直近100件を先に配信し、その後ライブ更新）

画面では待機中の取り込みキューと現在処理中の新着発言・過去ログ取得、成功／失敗した直近100件の処理、チャンネル別の処理済み発言数・検索可能な発言数・最終処理メッセージIDを確認できます。各チャンネルからDiscordへ移動できます。処理時間とキュー待ち時間を分けて表示し、失敗した処理は例外の種類も表示します。過去ログの共有取得は、まとめた要求数を併記します。

VCのライブ文字起こしはSTTで処理・RAG登録された時点でSSE配信し、画面に話者・チャンネル・時刻と本文を表示します。直近100件だけメモリ上に保持し、再起動で消えます。この画面とストリームは認証不要です。

発言数・文書数・チャンク数は添付・登録資料も含めてDBから集計するため、Bot再起動後も保持されます。「検索可能」は現在設定されているモデル・次元のベクトルがあり、文書が削除されていないDiscord発言の件数です。処理済み件数にはBot発言などの対象外・削除済みの記録も含みます。待機中・処理中・直近の履歴は起動中のみ保持されます。待機中の総件数と先頭100件を表示します。Discord全体の総発言数は取得していないため、残件数や進捗率は表示しません。

すべて認証不要です。無効にする場合は `HTTP_ENABLED=false` を設定します。旧 `.env` にこの値がある場合も引き続き無効になるので、有効化には `true` に変更してください。旧 `DASHBOARD_USERNAME` / `DASHBOARD_PASSWORD` は使用しません。メトリクスのカウンターはプロセス再起動でリセットされます。この画面からLLMへのチャットや設定変更はできません。

## Docker

### ユーザー別の開発環境

`docker compose up -d --build` で、Botと一緒に実行サービスと開発用イメージを用意します。
Discordの `/workspace`、`/ask`、メンション、`!ai`、Botへの返信、音声読み上げから同じ作業環境を操作できます。
添付は依頼者の `inbox` に保存されます。`/workspace` の返信は依頼元のチャンネルに表示され、
成果物は `outbox` に書いて `discord_attach_workspace_file` で返信に添付できます。
音声読み上げでの成果物と容量警告は、依頼元のテキストチャンネルに表示します。

| 言語 | MCPの `workspace_run` で指定できるコマンドの例 |
| --- | --- |
| Go | `go build -o outbox/app main.go`、`./outbox/app` |
| C++ | `g++ -std=c++20 main.cpp -o outbox/app`、`./outbox/app` |
| Java | `javac Main.java`、`java Main` |
| Python | `python3 main.py` |

LinuxのCPUアーキテクチャに合った実行ファイルも動かせます。受信ファイルには実行権限を付けずに保存するので、
実行する場合はワークスペース内で `chmod +x` を使います。Go、JDK 21、Python 3.13、GCC/G++、Make、
CMake、Ninja、Gitを同梱しています。外部ネットワークを遮断しているため、追加の依存はファイルとして取り込んでください。
gVisor上では `workspace_run` に実行ファイルのパスを直接指定すると、必要に応じて一時領域から起動します。
シェルやテストランナーがネイティブ実行ファイルを起動する場合は、そのファイルを `/tmp` にコピーしてから実行できます。

ユーザーIDごとにコンテナと名前付きボリュームが作られます。常駐を有効にするか、
`workspace_start_job` でバックグラウンド実行すると、Botの返信や再起動から独立して動作します。
ジョブの出力は `workspace_job_result` で取得できます。常駐を無効にした環境は既定で10分間操作がなければ停止します。
コンテナの停止後もファイルは残ります。Dockerエンジンが再起動すると常駐コンテナは再起動しますが、実行中のジョブは再開されません。

ワークスペースの永続ディスクは1ユーザー5 GB（10進）です。ビルドやバックグラウンドジョブが直接書き込む場合も
ファイルシステムが上限を適用し、使用量4 GBでDiscordの返信に警告を表示します。
稼働中のBotはバックグラウンド実行を開始したチャンネルも監視し、しきい値到達時に警告します。
更新前のファイルは初回起動時に新しいディスクにコピーし、移行元のボリュームは読み取り専用で保持します。

ユーザーのコマンドは非rootで実行されます。コンテナは読み取り専用のルートと外部ネットワークなしで動作し、
Botの設定やDockerソケットは渡しません。Linux標準ランタイムで起動する場合はホストの `/dev/fuse` が必要です。
gVisorでは組み込みのFUSEを使うため、`WORKSPACE_RUNTIME=runsc` などでホストに登録したランタイム名を指定します。
containerdシムで導入した場合は `WORKSPACE_RUNTIME=io.containerd.runsc.v1` を指定できます。
上限は稼働8環境、環境ごとに2 CPU・1 GiBメモリ・192プロセス、実行時の一時領域256 MiBです。
`WORKSPACE_MAX_RUNNING` と `WORKSPACE_IDLE_SECONDS` で稼働数と待機時間を変えられます。

### 起動設定

Docker Compose（BuildKit対応）が使える環境で、先に `.env` を設定してください。`HF_TOKEN` にHugging Faceのread権限のあるトークンを設定します。`EMBEDDING_MODEL=embeddinggemma-2` / `EMBEDDING_DIMENSION=768` を使用してください。

```bash
docker compose build
docker compose run --rm bot python -m ai_kun --check
docker compose up -d
docker compose logs -f bot
# 停止（データは名前付きボリュームへ保持）
docker compose down
```

コンテナは非rootで動き、`.env` はビルドコンテキストから除外します。埋め込みイメージの取得ステップにだけBuildKit secretとしてマウントし、`HF_TOKEN` を読み取ります。トークンをDockerのARG・ENV・レイヤーに保存せず、起動時のモデル取得も行いません。Botの設定は起動時に渡します。データは `bot-data` 名前付きボリュームです。ホストの `./data` とは別です。ボリューム削除は記憶も削除します。

ComposeはWeb UIの8080番ポートを公開します。Botとネットワーク名前空間を共有しているため、ポートマッピングは `embedding` サービスに設定しています。`compose.yaml` に `0.0.0.0:8080:8080` を直接指定しています。Dockerではコンテナ内の `HTTP_PORT` も8080に固定します。Embedding APIの11434番はホストへ公開しません。コンテナ内のHTTP待ち受けは `0.0.0.0` です。

APIベースURLはHTTPS、またはループバック・RFC1918のプライベートIPv4アドレスへのHTTPを指定できます。HTTPで許可する範囲は `127.0.0.0/8`、`::1`、`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16` と、承認済みホスト名 `localhost` / `localhost.localdomain` / `ip6-loopback` です。例えば `http://192.168.0.123:8080/v1` を使用できます。CGNAT・リンクローカル・公開IP・その他のホスト名はHTTPでは許可しません。設定時とAPI送信時には同じ宛先判定を使用し、URLの書き換えやリダイレクトは行いません。

```dotenv
LLM_BASE_URL=http://host.docker.internal:11434/v1
EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1
```

Composeには `host.docker.internal:host-gateway` のマッピングを設定しています。これは [Docker公式のhost-gateway指定](https://docs.docker.com/reference/cli/docker/container/run/#add-entries-to-container-hosts-file---add-host)に従っています。推論サーバーはDockerブリッジから到達できるインターフェースで待ち受ける必要があります。ホストの `127.0.0.1` にしか待ち受けていないサーバーには、この設定だけでは接続できません。ポート番号も実際の環境に合わせてください。

## 埋め込みサービス（CPUのみ）

`compose.yaml` の `embedding` サービスは、CPU用のllama.cppで [EmbeddingGemma 2のテキスト用GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF)（BF16）を提供します。`docker compose build` の際に `.env` の `HF_TOKEN` で認証し、固定リビジョンの重みをイメージの `/models/embeddinggemma-2.gguf` に組み込みます。取得失敗やトークン未設定ならビルドは失敗します。[RAGの原因調査・CPU測定結果](docs/rag-performance.md)を記録しています。Embeddingは最大16チャンクずつ送り、キャッシュの読み書きもまとめて処理します。既定の900文字チャンクが512トークンを超えても処理できるよう、サーバーのbatch/ubatchは8192に設定しています。

Botは埋め込みサービスのネットワーク名前空間を共有し、`http://127.0.0.1:11434/v1` へ接続します。埋め込みAPIはホストやLANにポート公開せず、ヘルスチェック成功後にBotを起動します。GPUは使いません。埋め込みコンテナは非root、読み取り専用ファイルシステムで動作します。モデル用ボリュームは不要です。

ComposeではBotのEmbedding接続先・モデル・次元を同梱サーバーの `http://127.0.0.1:11434/v1` / `embeddinggemma-2` / 768に固定し、旧 `.env` の値を上書きします。Docker以外で旧設定の `gemma2` / 3072次元を使用していた場合は `.env` も変更してください。モデル・次元が異なる既存ベクトルは検索対象外になるため、既存資料の再取り込みが必要です。

## systemd

`deploy/systemd/ai-kun.service` を用意しています。専用ユーザーと `/opt/ai-kun` への配置を前提にした例です。実際のユーザー・パスに変更し、仮想環境、`.env`、書き込み可能な `data` ディレクトリを用意してからインストールしてください。サービスの自動登録・起動は行いません。

## 開発・確認

```bash
uv sync --locked --extra dev
uv run pytest -q
uv run ruff check ai_kun tests
uv run ruff format --check ai_kun tests
```

テストは一時DBと模擬APIを使用します。設定検証、登録・再起動・検索・削除、履歴のページング・重複防止・再開、Discordのレート制限追従・429待機、API送信・保存・応答での原文保持、ツール呼び出し、Discordの許可判定、認証不要のWeb UIを確認します。Discord実サーバー・外部LLM・Tavily・ASRモデルの実機疎通は別途必要です。

## 困ったとき

| 症状 | 確認すること |
| --- | --- |
| `--check` が設定エラー | `.env` のプレースホルダー、APIベースURL、ID を確認 |
| Botがオンラインにならない | トークン、ネットワーク、Message Content Intentを確認 |
| コマンドが見えない | Application ID・GUILD_ID・招待スコープ、起動時の同期エラーを確認 |
| 返信しない | ギルドとチャンネルIDが一致するか、先頭メンション/`!ai`またはこのBotへの返信を使っているか確認 |
| 外部サービスが応答できない | 利用先モデル・API形式・キー・次元・タイムアウトを確認 |
| 記憶が見つからない | 登録の完了、モデル変更、検索スコア、記憶参照を拒否する表現の有無を確認 |

## 構成

```text
ai_kun/
  __main__.py             起動・設定検証
  adapters/discord_bot.py Discord接続・コマンド・アクセス制御
  chat.py                 応答生成・記憶参照・ツールループ
  memory.py               資料・履歴登録・Embedding・NumPy検索・LLM・ASR
  history.py              Discord履歴取得・速度調整・進捗再開
  db.py                   SQLiteスキーマ
  tools/__init__.py       Tavily検索・Discord MCPのツール連携
  discord_mcp.py          Discord読み取り専用MCPサーバー／クライアント
  observability.py        メトリクス・監査
  http_server.py          任意の運用HTTP
  config.py / errors.py   設定・例外
```
