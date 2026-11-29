/* Sends your Jarvis key with every API call and asks for it once if the server is locked.
   Loaded first, before the page's own script, so even its first requests carry the key. */
'use strict';
(function () {
  const KEY_KEY = 'jarvis_key';
  const lsGet = (k) => { try { return localStorage.getItem(k) || ''; } catch (e) { return ''; } };
  const realFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    init = init || {};
    const url = typeof input === 'string' ? input : (input && input.url) || '';
    const key = lsGet(KEY_KEY);
    if (url.includes('/api/') && key) {
      const headers = {};
      if (init.headers) new Headers(init.headers).forEach((v, k) => { headers[k] = v; });
      headers.Authorization = 'Bearer ' + key;
      init = Object.assign({}, init, { headers });
    }
    return realFetch(input, init).then((res) => { if (res.status === 401 && url.includes('/api/')) showLock(); return res; });
  };
  let lockShown = false;
  function showLock(message) {
    if (lockShown) return;
    lockShown = true;
    if (!document.body) { lockShown = false; document.addEventListener('DOMContentLoaded', () => showLock(message)); return; }
    const el = document.createElement('div');
    el.className = 'lock';
    el.innerHTML = '<div><h2>J.A.R.V.I.S.</h2><p>This Jarvis is locked. Enter your Jarvis key (the admin token you set in Railway).</p>' +
      '<input id="lockKey" type="password" autocomplete="off" placeholder="Jarvis key"><div class="err" id="lockErr"></div><button id="lockGo">Unlock</button></div>';
    document.body.appendChild(el);
    const go = async () => {
      const key = document.querySelector('#lockKey').value.trim();
      if (!key) return;
      const res = await realFetch(apiBase() + '/api/push/key', { headers: { Authorization: 'Bearer ' + key } }).catch(() => null);
      if (res && res.ok) { try { localStorage.setItem(KEY_KEY, key); } catch (e) { /* ignore */ } location.reload(); }
      else document.querySelector('#lockErr').textContent = res ? "That key didn't work." : "Can't reach Jarvis.";
    };
    document.querySelector('#lockGo').onclick = go;
    document.querySelector('#lockKey').addEventListener('keydown', (e) => { if (e.key === 'Enter') go(); });
    if (message) document.querySelector('#lockErr').textContent = message;
  }

})();
