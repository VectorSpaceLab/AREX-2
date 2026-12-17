FROM ubuntu:24.04

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        g++ python3 python3-pip curl ca-certificates fd-find ripgrep && \
    ln -sf /usr/bin/fdfind /usr/local/bin/fd && \
    pip3 install --break-system-packages requests && \
    rm -rf /var/lib/apt/lists/*

# Pre-install Claude Code
RUN curl -fsSL https://claude.ai/install.sh | bash -s -- && \
    echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc

# Pre-install Codex and Pi CLIs (need Node.js via nvm)
ENV NVM_DIR="/root/.nvm"
ARG PI_CODING_AGENT_VERSION=0.84.3
RUN curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | bash && \
    . "$NVM_DIR/nvm.sh" && \
    nvm install 22 && nvm alias default 22 && \
    npm install -g @openai/codex@latest && \
    npm install -g --ignore-scripts \
        "@earendil-works/pi-coding-agent@${PI_CODING_AGENT_VERSION}" && \
    ln -sf "$(which node)" /usr/local/bin/node && \
    ln -sf "$(which codex)" /usr/local/bin/codex && \
    ln -sf "$(which pi)" /usr/local/bin/pi && \
    pi --version

ENV CLAUDE_CODE_MAX_OUTPUT_TOKENS=128000

WORKDIR /app
