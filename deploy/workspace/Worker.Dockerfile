FROM docker:27-cli AS docker-cli
FROM python:3.13-slim
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker
RUN pip install --no-cache-dir 'aiohttp>=3.12,<4'
WORKDIR /app
COPY ai_kun/workspace_worker.py ./
CMD ["python", "/app/workspace_worker.py"]
