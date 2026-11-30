'use strict';
/*
 * Links Jarvis to WhatsApp by QR code (the WhatsApp Web / "Linked devices" protocol).
 *
 * Safety rules built in:
 *  - Only the owner's own "Message yourself" chat is read. Messages from other people or groups are ignored.
 *  - Nothing is sent except replies to the owner's own chat.
 *  - It talks only to the Jarvis server on this machine (127.0.0.1), using a shared secret.
 */
const http = require('http');
const fs = require('fs');
const path = require('path');
const pino = require('pino');
const {
  default: makeWASocket,
  useMultiFileAuthState,
  DisconnectReason,
  jidNormalizedUser,
  downloadMediaMessage,
  fetchLatestBaileysVersion,
  Browsers,
} = require('@whiskeysockets/baileys');

const AUTH_DIR = path.resolve(process.env.WA_AUTH_DIR || path.join(__dirname, 'wa_auth'));
const PY_URL = (process.env.WA_PY_URL || 'http://127.0.0.1:7777').replace(/\/$/, '');
const SECRET = process.env.WA_SECRET || '';
const PORT = parseInt(process.env.WA_BRIDGE_PORT || '7790', 10);
const MAX_AGE_SECONDS = 90;          // ignore old messages replayed after a reconnect
const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
const logger = pino({ level: process.env.WA_LOG_LEVEL || 'warn' });

// Works behind a proxy too (HTTPS_PROXY), otherwise connects directly.
let proxyAgent;
const proxyUrl = process.env.HTTPS_PROXY || process.env.https_proxy;
if (proxyUrl) {
  const { HttpsProxyAgent } = require('https-proxy-agent');
  proxyAgent = new HttpsProxyAgent(proxyUrl);
}

let sock = null;
let selfIds = new Set();
let selfJid = '';
let stopping = false;
const sentIds = new Set();            // ids of messages we sent, so we never answer ourselves

function remember(id) {
  if (!id) return;
  sentIds.add(id);
  if (sentIds.size > 500) sentIds.delete(sentIds.values().next().value);
}

async function post(event) {
  try {
    await fetch(`${PY_URL}/internal/whatsapp/event`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-internal-secret': SECRET },
      body: JSON.stringify(event),
    });
  } catch (e) {
    logger.warn({ err: String(e) }, 'could not reach the Jarvis server');
  }
}

function wipeAuth() {
  const name = path.basename(AUTH_DIR);
  if (name !== 'wa_auth' && name !== 'auth') return; // never delete anything that isn't clearly the link folder
  fs.rmSync(AUTH_DIR, { recursive: true, force: true });
}

function textOf(content) {
  return (
    content.conversation ||
    (content.extendedTextMessage && content.extendedTextMessage.text) ||
    (content.imageMessage && content.imageMessage.caption) ||
    ''
  );
}

async function handleMessage(msg) {
  if (!msg.message || !msg.key) return;
  const remote = jidNormalizedUser(msg.key.remoteJid || '');
  if (!msg.key.fromMe || !selfIds.has(remote)) return;   // only the owner's own self-chat
  if (sentIds.has(msg.key.id)) return;                   // our own replies
  const ts = Number(msg.messageTimestamp || 0);
  if (ts && Date.now() / 1000 - ts > MAX_AGE_SECONDS) return;
  const m = msg.message;
  const content = (m.ephemeralMessage && m.ephemeralMessage.message) ||
    (m.viewOnceMessage && m.viewOnceMessage.message) || m;
  const text = textOf(content);
  let image = '';
  if (content.imageMessage) {
    const buf = await downloadMediaMessage(msg, 'buffer', {}, { logger, reuploadRequest: sock.updateMediaMessage });
    if (buf.length <= MAX_IMAGE_BYTES) image = buf.toString('base64');
  }
  if (!text && !image) return;
  await post({ type: 'message', id: msg.key.id, text, image });
}

async function start() {
  const { state, saveCreds } = await useMultiFileAuthState(AUTH_DIR);
  let version;
  try { ({ version } = await fetchLatestBaileysVersion()); } catch (e) { /* use the library default */ }
  sock = makeWASocket({
    version,
    auth: state,
    logger,
    browser: Browsers.macOS('Jarvis'),
    printQRInTerminal: false,
    syncFullHistory: false,
    markOnlineOnConnect: false,
    agent: proxyAgent,
    fetchAgent: proxyAgent,
  });
  sock.ev.on('creds.update', saveCreds);

  sock.ev.on('connection.update', async (update) => {
    const { connection, lastDisconnect, qr } = update;
    if (qr) await post({ type: 'qr', qr });
    if (connection === 'open') {
      const me = sock.user || {};
      selfJid = jidNormalizedUser(me.id || '');
      selfIds = new Set([selfJid, me.lid ? jidNormalizedUser(me.lid) : ''].filter(Boolean));
      await post({ type: 'open', number: selfJid.split('@')[0], name: me.name || '' });
    }
    if (connection === 'close') {
      const code = lastDisconnect && lastDisconnect.error && lastDisconnect.error.output
        ? lastDisconnect.error.output.statusCode : undefined;
      const loggedOut = code === DisconnectReason.loggedOut;
      await post({ type: 'close', code: code || 0, loggedOut });
      if (loggedOut) {                 // unlinked from the phone: forget the link and stop
        wipeAuth();
        process.exit(0);
      }
      if (!stopping) setTimeout(() => start().catch(fail), 2500);   // QR expired or network blip: fresh socket
    }
  });

  sock.ev.on('messages.upsert', async ({ messages, type }) => {
    if (type !== 'notify') return;
    for (const msg of messages) {
      try { await handleMessage(msg); } catch (e) { logger.warn({ err: String(e) }, 'message skipped'); }
    }
  });
}

function fail(e) {
  logger.error({ err: String(e) }, 'bridge error');
  post({ type: 'error', detail: String(e).slice(0, 200) }).finally(() => process.exit(1));
}

// ---- tiny local control server: Jarvis asks us to send a reply or to log out ----
function readJson(req) {
  return new Promise((resolve) => {
    let data = '';
    req.on('data', (c) => { data += c; if (data.length > 1e6) req.destroy(); });
    req.on('end', () => { try { resolve(JSON.parse(data || '{}')); } catch (e) { resolve({}); } });
  });
}

const server = http.createServer(async (req, res) => {
  const reply = (code, body) => { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
  if (!SECRET || req.headers['x-internal-secret'] !== SECRET) return reply(403, { error: 'forbidden' });
  if (req.method === 'GET' && req.url === '/health') return reply(200, { ok: true, linked: !!selfJid });
  if (req.method === 'POST' && req.url === '/send') {
    const { text } = await readJson(req);
    if (!sock || !selfJid) return reply(409, { error: 'not linked' });
    if (!text) return reply(400, { error: 'no text' });
    try {
      const sent = await sock.sendMessage(selfJid, { text: String(text).slice(0, 4000) });
      remember(sent && sent.key && sent.key.id);
      return reply(200, { ok: true });
    } catch (e) { return reply(500, { error: String(e).slice(0, 200) }); }
  }
  if (req.method === 'POST' && req.url === '/logout') {
    stopping = true;
    try { if (sock) await sock.logout(); } catch (e) { /* already unlinked */ }
    wipeAuth();
    reply(200, { ok: true });
    return setTimeout(() => process.exit(0), 200);
  }
  return reply(404, { error: 'not found' });
});

for (const sig of ['SIGTERM', 'SIGINT']) {
  process.on(sig, () => { stopping = true; try { if (sock) sock.end(undefined); } catch (e) { /* closing */ } process.exit(0); });
}

server.listen(PORT, '127.0.0.1', () => {
  start().catch(fail);
});
