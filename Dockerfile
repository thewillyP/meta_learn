FROM ghcr.io/astral-sh/uv:python3.13-trixie-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates \
      git \
      libegl1 \
      libgl1-mesa-dri \
      openssh-client && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN UV_PROJECT_ENVIRONMENT=/usr/local uv sync --locked --no-cache --compile-bytecode --no-install-project \
      --no-default-groups --extra runner --extra test --extra cuda13 --group rl

RUN UV_TOOL_DIR=/opt/uv-tools UV_TOOL_BIN_DIR=/usr/local/bin uv tool install --no-cache clearml-agent==4.0.19

# The agent has its own Python. These two make it start jobs with the one above and install nothing.
ENV CLEARML_AGENT_SKIP_PYTHON_ENV_INSTALL=1
ENV CLEARML_AGENT_SKIP_PIP_VENV_INSTALL=/usr/local/bin/python

WORKDIR /
CMD ["bash"]
