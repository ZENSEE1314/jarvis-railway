# JARVIS Railway

Mobile-first J.A.R.V.I.S. server for Railway with:

- voice and typed chat input
- Ollama first, Gemini fallback
- persistent memory with duplicate merging
- supervisor dispatch to specialist agents
- task dashboard with pending, running, done, and error states
- logs for task creation, routing, and updates
- MCP connector metadata for future OAuth/API integrations
- Mark-XXXIX-OR-inspired local desktop tools for offline PC actions

## Mark-XXXIX-OR Integration

This project now uses ideas from `FatihMakes/Mark-XXXIX-OR` for the local
desktop action layer: app launching, file handling, desktop organization,
reminders, memory, and missing-skill logging. The code is adapted into this repo
as lightweight standard-library handlers, so Desktop JARVIS can do easy PC tasks
offline before asking online AI.

## Run locally

```bash
pip install -r requirements.txt
python server.py
```

Open `http://localhost:7777`.

## Ollama Codex Model

Default Railway Ollama model:

```bash
qwen2.5:0.5b
```

This local model runs inside Railway without Ollama Cloud login. If you want to
use the Kimi cloud model, the Railway container must be authenticated with
Ollama Cloud first; otherwise Ollama returns `401 Unauthorized`.

Launch Codex locally with Kimi if your PC Ollama is logged in:

```bash
ollama launch codex --model kimi-k2.7-code:cloud
```

JARVIS uses this model through `OLLAMA_MODEL`. Override it in `.env` or Railway variables when you want a different model.

## Environment

Copy `env.example` to `.env` or set the same values in Railway.

- `OLLAMA_URL`: Ollama server URL.
- `OLLAMA_MODEL`: model name for Ollama chat.
- `GEMINI_API_KEY`: optional fallback key.
- `JARVIS_USER_NAME`: how JARVIS addresses you.
- `JARVIS_DATA_DIR`: folder for JSON memory, tasks, logs, agents, and MCP connector records.
- `PORT`: server port. Railway sets this automatically.

## Agent Setup

The first run creates these agents in `JARVIS_DATA_DIR`:

- Supervisor: routes work and watches status.
- Coder: coding, bug fixes, deployment, checks.
- Marketer: social, outreach, campaigns, emails.
- Content Writer: articles, scripts, captions, copy.
- Admin: review and quality checks.
- Scheduler: dates, deadlines, reminders, meetings.
- Accountant: bills, invoices, budgets, money tracking.

## Desktop JARVIS

Railway is the online brain/dashboard. Desktop JARVIS is the normal PC screen:
chat in the center, agents and task counts on the left, calendar/tasks/logs on
the right, plus local PC actions.

Work is saved by default to:

```text
%USERPROFILE%\Documents\Jarvis Work
```

Desktop JARVIS also builds a local brain in:

```text
%USERPROFILE%\Documents\Jarvis Work\brain
```

It stores local memory and chat history there, merges repeated memories, and
uses that data before asking the online AI. Easy tasks run offline, including:

- opening apps, folders, files, and URLs
- listing Desktop, Downloads, and Documents
- finding files by name
- reading text files
- creating folders
- writing simple text to files
- organizing Desktop by file type
- checking disk/storage usage
- saving notes
- remembering facts
- searching local memory
- creating reminders and calendar entries
- answering date/time
- showing the work folder
- logging missing skills/tools to add later

Reminder examples:

```text
remind me tomorrow at 3pm to call supplier
set a reminder today 6:30pm check invoices
schedule meeting next friday at 10am
show reminders
```

If JARVIS cannot do something locally, it can save the request to:

```text
%USERPROFILE%\Documents\Jarvis Work\brain\missing_skills.json
```

Those missing-skill items also show in the desktop task list for the coder agent.

Run the desktop app:

Double-click **`JARVIS.bat`** (the only launcher; it downloads/updates,
cleans old launchers, and runs JARVIS). Or:

```text
python desktop_jarvis.py
```

### PC agent (free models, acts on your PC)

Desktop chat runs a real agent loop on the PC: the model calls tools
(read/write/edit files, run shell, fetch pages, open apps), sees the
results, verifies, then answers. Free models only, in order:
FreeLLMAPI gateway -> Gemini free tier (if `GEMINI_API_KEY` set) ->
local Ollama. No paid API.

Setup:

1. Copy `env.example` to `.env` in the same folder as `desktop_jarvis.py`.
2. Put your gateway key in `FREELLM_API_KEY`. `FREELLM_URL` must be
   reachable from the PC (`http://localhost:3001/v1` only if the gateway
   runs on this PC).
3. Check everything: `python check_jarvis.py` (never prints key values).
4. Start: double-click `JARVIS.bat` (downloads latest, cleans, starts).
5. Test: ask "create hello.txt with hello zen, then read it back".
   The file lands in the Jarvis Work folder.

If the agent fails, the chat now shows the real reason (gateway not
reachable, key rejected, rate limited) instead of a generic reply.

### Face swap, Muse bridge, self-upgrade

- **Face swap (local, GPU):** ask JARVIS to swap a face from a source image
  onto a target image/video. It uses FaceFusion + inswapper headless
  (`face_swap` tool) when installed; if not, it says so and gives the
  install command instead of refusing. Install: say `install face swap`,
  then `install face swap confirm` (background task, downloads FaceFusion
  into the Jarvis Work folder; set `FACEFUSION_DIR` in `.env` to use an
  existing install). Output lands in `Jarvis Work\face_swap\`.
- **Muse tasks JARVIS:** three routes, same queue
  (`Jarvis Work\jarvis_tasks\pending|running|done|failed\*.json`):
  1. File/CLI: `python muse_bridge.py add "..."`, `list`, `wait <id>`.
  2. Local API: `POST http://127.0.0.1:8765/api/tasks`
     `{"prompt": "...", "kind": "agent|face_swap|install_face_swap|self_upgrade", "source": "muse"}`,
     `GET /api/tasks`, `GET /api/tasks/<id>`. Set `JARVIS_TASK_TOKEN` in
     `.env` to require an `X-Jarvis-Token` header.
  3. Remote: Muse creates a task on the Railway server (`POST /api/tasks`);
     the desktop app polls it (set `JARVIS_PC_POLL=0` to disable), runs the
     agent loop on the PC, and completes it with the result.
  Say `task status` in chat to see the queue.
- **Self-upgrade:** say `upgrade yourself`. JARVIS runs
  `git pull --ff-only`, compiles, and runs its unit tests; a dirty tree
  stops it instead of overwriting local changes. Restart after upgrading.



Build a Windows `.exe` (optional):

```text
pip install pyinstaller
python -m PyInstaller --noconfirm --clean --name Desktop-JARVIS --console --add-data "desktop.html;." desktop_jarvis.py
```

The executable will be created at:

```text
dist\Desktop-JARVIS\Desktop-JARVIS.exe
```

Keep `Desktop-JARVIS.exe` together with its `_internal` folder.

Desktop chat works like a normal AI chat. You do not need command prefixes.
Examples:

```text
Open my work folder
Write a social post for my new app
Schedule a meeting tomorrow at 3pm
Fix the website bug
Show me what tasks are pending
```

The microphone button uses browser speech recognition when available. The
speaker button repeats the last response with Windows text-to-speech.

Click `Wake Mode` to enable online listening mode. When it is on, say `Jarvis`
to start a conversation. After that, keep talking normally. JARVIS keeps
listening for your next answer or instruction.

```text
Jarvis
Jarvis open my work folder
what tasks are pending
write a social post for my app
add a reminder tomorrow
no
```

If you only say `Jarvis`, it answers that it is listening and waits for your
next sentence. After each request it asks if you want anything else. Say `no`,
`that's all`, `done`, `stop`, or `sleep` to end the conversation until you call
`Jarvis` again.

## PC JARVIS Worker

The older console worker is still available if you want a lightweight terminal
mode.

Run interactive console PC JARVIS:

```text
python pc_jarvis.py --speak
```

The interactive launcher speaks replies with Windows text-to-speech. Type
`listen` for microphone input after installing optional voice packages:

```powershell
pip install SpeechRecognition pyaudio
```

Useful interactive commands:

```text
chat help me plan today
task fix the website bug
open https://github.com/ZENSEE1314/jarvis-railway
open notepad
note remember this idea for my business
listen
poll
work folder
status
```

Run the background task worker:

```text
python pc_jarvis.py --poll
```

This polls Railway for pending tasks, claims them, performs safe local actions
that it understands, writes a result file, and updates the dashboard.

Run optional PC awareness:

```text
python pc_jarvis.py --awareness
```

Awareness mode logs foreground window titles only, so JARVIS can learn context
like which app or project you are working in. It does not record keystrokes,
passwords, screenshots, or hidden screen content.

For private worker endpoints, set `JARVIS_WORKER_TOKEN` in Railway and set the
same local environment variable before running the PC worker.

## MCP And Accounts

The app stores connector status and notes, not raw passwords. Real account control should be added through secure MCP servers, OAuth, scoped API tokens, or Railway secrets. Add connectors through `/api/mcp/connectors`, then wire the corresponding MCP tool server behind the agent that needs it.

## Builds and git

`build me <something>` in chat (PC only, needs Claude Code and `JARVIS_CHAT_BUILD=1`) builds the
project in its own folder, then commits and pushes it to `JARVIS_PROJECTS_REMOTE`
(default in `env.example`: the private `ZENSEE1314/jarvis-projects` repo). Pushing uses the git
credentials already set up on the PC, so run `git ls-remote <url>` once to check you're logged in.
Folders containing `.env` files, keys or token-like strings are not uploaded.

## Memory, WhatsApp, email and calendar

**Memory vault.** Jarvis writes what happens as linked markdown notes in `JARVIS_VAULT_DIR`
(`Conversations/` per day, `Projects/` per build, `Facts/` for "remember that ...", `Lessons.md` for
failed builds). Open that folder in Obsidian to browse it. Before answering, Jarvis looks up related
notes. Anything that looks like a key or token is replaced with `[redacted]` before it is written.
Set a private git repo on the Settings page to back the vault up every 10 minutes. Put the vault on a
Railway volume, or it is lost on redeploy.

**Settings page.** Set `JARVIS_ADMIN_TOKEN` in Railway, then open `/settings`. Email, calendar, WhatsApp
and backup details are entered there. Secrets are saved on the server (file mode 600, not encrypted) and
are never sent back to the page.

**Email and calendar are read-only.** Email uses IMAP with an app password and opens the inbox read-only.
Calendar uses the private iCal link. Say "check my email" or "what's on my schedule today/tomorrow/this week".
These replies are built directly and are not sent to an AI model.

**WhatsApp** (Meta WhatsApp Cloud API):
1. Create a Meta developer app with the WhatsApp product and note the phone number ID, a permanent access token and the app secret.
2. Set the webhook to `https://<your-app>/webhook/whatsapp` with your verify token, and subscribe to `messages`.
3. Enter those values and your own number on `/settings`, then press "Send test message".

Only signed requests from Meta and only messages from your number are answered. WhatsApp only lets Jarvis
message you freely within 24 hours of your last message to it; outside that window, proactive messages
need an approved message template (not built yet).

**Proactive updates.** When switched on, Jarvis checks every 5 minutes and WhatsApps you about new
email and events starting in 10 to 25 minutes.

Run the tests with `pip install httpx` then `python -m unittest tests.test_assistant`.

## Tasks run themselves

Say what you want ("write a post about coffee", "make me a poster like this photo", "check my open
pull requests"). Jarvis creates a task, hands it to the right agent and runs it on the server straight
away. You get the result in the chat, or, for slower work, a note that it's still going and the finished
result appears in the chat by itself. The Dashboard shows every task with its status, result and any
image, plus **Run again** and **Remove**. Tasks created from the dashboard or the API are picked up
within about 10 seconds, and tasks interrupted by a redeploy are queued again.

- Only requests become tasks ("create now", "can you write ..."), not statements.
- Poster or image requests use the last photo you sent as a style reference.
- Code builds (`build me ...`) run only where Claude Code is installed, see above. Elsewhere the Coder
  agent answers with code in the result.
- Video needs a video provider enabled on the AI gateway. Without one the task fails with that reason.

## Connectors

The Dashboard shows the real state of each connector (not configured, configured, connected or error)
with a **Test** button. Set them up on `/settings`.

| Connector | What it does |
|---|---|
| Email (IMAP) / Google Workspace | "check my email" (read-only). Gmail needs an app password. |
| Calendar (iCal link) | "what's on my schedule today / tomorrow / this week" |
| GitHub | token needed. "show my repos", "my open pull requests", "issues in owner/repo" (read-only) |
| WhatsApp | command Jarvis and get results from your number |
| Remote MCP server | `mcp tools` lists its tools, `mcp call tool_name {"arg": "value"}` runs one |
| Memory vault | linked notes, optional git backup |

Google Drive and Docs are not supported.

Tests: `python -m unittest tests.test_assistant tests.test_engine` (needs `pip install httpx`).

## WhatsApp by QR code

On `/settings`, press **Link WhatsApp**, then on your phone open WhatsApp, Settings, Linked devices, Link a
device, and scan the code. After that, message yourself (the "Message yourself" chat) to command Jarvis; it
answers there. Photos work too, and proactive updates arrive in the same chat.

- Jarvis reads only your own "Message yourself" chat, never other people's or groups' messages, and only
  sends replies there.
- It is **unofficial** (the WhatsApp Web protocol through the Baileys library). WhatsApp can restrict or ban
  numbers that use unofficial tools, so a spare number is safest.
- The link is kept in `data/wa_auth`. Without a persistent volume you scan again after each deploy.
- It needs Node.js. The Docker image includes it (`whatsapp_bridge/`, packages installed from the lockfile).
- The official Meta API route (below it on the Settings page) still works and is ban-safe.

## The Jarvis app (orb, voice, weather, notifications)

Open `/app` on your phone. It's an installable web app: in Chrome choose "Install app" / "Add to Home
Screen"; on iPhone use Share, "Add to Home Screen" (notifications need iOS 16.4 or newer and the installed app).

- **Home:** a live orb. **Tap it once** to wake Jarvis (browsers only allow sound after a tap): you get a short
  power-up sound and a spoken briefing: the time, the weather, what's left on your calendar, and which tasks
  finished, failed or are still running. **Hold the orb to talk** and release to send, or tap it to start and tap
  again to stop. Or type in the bar at the bottom. Jarvis speaks his replies (switch with the Voice chip).
- **Cards:** weather (set a city or use your location), today's schedule, and tasks (pending, working, done, failed).
  They refresh every minute and after every message.
- **Notifications:** press the bell chip. Jarvis sends a notification when a task finishes or fails, and for new
  email and meetings starting soon when proactive updates are on. If the app is open in front of you it doesn't
  buzz the phone as well.
- **Music:** Jarvis plays his own synthesized power-up sound. The Iron Man music is copyrighted and not included;
  in the settings gear you can choose a music file of your own. It stays on your phone and plays as the intro.
- **Weather** comes from Open-Meteo (free, no key). Voice input needs a browser with speech recognition
  (Chrome, Edge, Safari).
- **Locked by default once `JARVIS_ADMIN_TOKEN` is set:** the API (chat, dashboard, briefing, settings) needs your
  Jarvis key, which is that same token. The app asks for it once and keeps it on the phone. Without a token set,
  the API is open to anyone who has the address.

Push keys are created on first run and kept in the data folder; without a persistent volume you re-enable
notifications after each deploy. To keep them stable, set `JARVIS_VAPID_PRIVATE_PEM`.

