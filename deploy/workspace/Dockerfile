FROM golang:1.25-trixie AS go

FROM python:3.13-slim-trixie
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake file git ninja-build openjdk-21-jdk-headless pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --no-create-home --uid 10001 developer \
    && install -d -o developer -g developer /workspace /workspace/inbox /workspace/outbox
COPY --from=go /usr/local/go /usr/local/go
COPY deploy/workspace/agent.py /opt/workspace-agent.py
ENV PATH="/usr/local/go/bin:${PATH}" HOME=/workspace TMPDIR=/tmp \
    GOCACHE=/workspace/.cache/go-build GOPATH=/workspace/.go GOTOOLCHAIN=local \
    GOPROXY=off GOSUMDB=off PYTHONUNBUFFERED=1
USER 10001:10001
WORKDIR /workspace
CMD ["sleep", "infinity"]
