FROM golang:1.25-trixie AS go

FROM python:3.13-slim-trixie
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake file git ninja-build openjdk-21-jdk-headless pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --no-create-home --uid 10001 developer \
    && install -d -o developer -g developer /workspace /workspace/inbox /workspace/outbox
RUN apt-get update \
    && apt-get install -y --no-install-recommends e2fsprogs fuse2fs fuse3 \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -m 0700 /var/lib/workspace-disk /var/lib/workspace-legacy \
    && install -d -o developer -g developer /var/lib/workspace-legacy/files \
        /var/lib/workspace-legacy/files/inbox /var/lib/workspace-legacy/files/outbox
COPY --from=go /usr/local/go /usr/local/go
COPY deploy/workspace/agent.py /opt/workspace-agent.py
COPY deploy/workspace/start.sh /opt/workspace-start.sh
ENV PATH="/usr/local/go/bin:${PATH}" HOME=/workspace TMPDIR=/tmp \
    GOCACHE=/workspace/.cache/go-build GOPATH=/workspace/.go GOTOOLCHAIN=local \
    GOPROXY=off GOSUMDB=off PYTHONUNBUFFERED=1 WORKSPACE_DISK_BYTES=5000000000
WORKDIR /
CMD ["/bin/sh", "/opt/workspace-start.sh"]
