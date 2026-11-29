/* Jarvis service worker: installable app, works offline for the shell, and shows push notifications. */
const CACHE = 'jarvis-shell-v1';
const SHELL = ['/app', '/web/home.css', '/web/home.js', '/web/auth.js', '/manifest.json', '/icon-192.png'];

self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).catch(() => {}).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()));
});

// Network first so a new version shows up straight away; the cached copy is only for when you're offline.
self.addEventListener('fetch', (event) => {
  const req = event.request;
  const url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== location.origin) return;
  if (url.pathname.startsWith('/api/') || url.pathname.startsWith('/media/') || url.pathname === '/health') return;
  event.respondWith(
    fetch(req).then((res) => {
      if (res.ok) { const copy = res.clone(); caches.open(CACHE).then((c) => c.put(req, copy)); }
      return res;
    }).catch(() => caches.match(req).then((hit) => hit || caches.match('/app'))));
});

self.addEventListener('push', (event) => {
  let data = {};
  try { data = event.data ? event.data.json() : {}; } catch (e) { data = { title: 'Jarvis', body: event.data ? event.data.text() : '' }; }
  event.waitUntil((async () => {
    // If the app is open and in front of you, the app already shows it: don't buzz the phone as well.
    const windows = await self.clients.matchAll({ type: 'window', includeUncontrolled: true });
    if (windows.some((w) => w.visibilityState === 'visible' && w.focused)) {
      windows.forEach((w) => w.postMessage({ type: 'push', data }));
      return;
    }
    await self.registration.showNotification(data.title || 'Jarvis', {
      body: data.body || '',
      icon: '/icon-192.png',
      badge: '/icon-192.png',
      tag: data.tag || 'jarvis',
      renotify: true,
      data: { url: data.url || '/app' },
    });
  })());
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const target = (event.notification.data && event.notification.data.url) || '/app';
  event.waitUntil((async () => {
    const windows = await self.clients.matchAll({ type: 'window', includeUncontrolled: true });
    for (const w of windows) { if ('focus' in w) { await w.focus(); return; } }
    await self.clients.openWindow(target);
  })());
});
