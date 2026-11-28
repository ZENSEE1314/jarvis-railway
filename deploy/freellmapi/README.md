# Deploy FreeLLMAPI on Railway (for JARVIS)

JARVIS calls this gateway first (`FREELLM_URL`), then falls back to Ollama / Gemini.

## 1. Create the gateway service
In your existing JARVIS Railway project: **New → Docker Image** →
`ghcr.io/tashfeenahmed/freellmapi:latest`  (or deploy this folder's Dockerfile).

## 2. Variables (gateway service)
| Variable | Value |
|---|---|
| `ENCRYPTION_KEY` | output of `openssl rand -hex 32` (keep it; losing it makes stored keys unreadable) |
| `PORT` | `3001` |
| `FREEAPI_CONFIG_JSON` | `{"admin":{"email":"you@example.com","password":"<strong password>"}}` — creates the dashboard account at boot and closes the open first-run setup page |

## 3. Persistent volume
Add a Volume to the gateway service mounted at `/app/server/data` (SQLite + stored keys).

## 4. Provider keys
Open the gateway's public domain (Settings → Networking → Generate Domain), log in, add free
provider keys (Groq, Google, Cerebras, OpenRouter, …) on the **Keys** page, and copy the
unified `freellmapi-…` key.
Afterwards you can **remove the public domain**; JARVIS only needs the private network.

## 5. Point JARVIS at it (JARVIS service variables)
```
FREELLM_URL=http://<gateway-service-name>.railway.internal:3001/v1
FREELLM_API_KEY=freellmapi-...
FREELLM_MODEL=auto
```
Use the gateway's *private* hostname so the API is never exposed publicly. If you keep a public
domain, use `https://<domain>/v1`; the unified key is then the only protection, so keep it secret.

Verify: JARVIS `/api/health` (or the health endpoint) should report `freellm: configured`.
