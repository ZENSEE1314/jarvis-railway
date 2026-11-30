# Stage 1: install the WhatsApp bridge's Node packages (one of them is fetched from git).
FROM node:20-slim AS whatsapp
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /wa
COPY whatsapp_bridge/package.json whatsapp_bridge/package-lock.json ./
RUN npm ci --omit=dev --no-audit --no-fund

# Stage 2: the Jarvis server.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates zstd git libstdc++6 && \
    rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://ollama.com/install.sh | sh

# Node.js, only used to run the WhatsApp QR bridge.
COPY --from=whatsapp /usr/local/bin/node /usr/local/bin/node

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
COPY --from=whatsapp /wa/node_modules /app/whatsapp_bridge/node_modules
RUN node --version

EXPOSE 7777

COPY start.sh /start.sh
RUN chmod +x /start.sh
CMD ["bash", "/start.sh"]
