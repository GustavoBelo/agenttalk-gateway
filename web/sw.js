// No offline caching: audio and API traffic must always hit the network. The worker exists for
// installability and to show Web Push notifications.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', () => {});

// Same-origin paths only: a push payload must never be able to open an arbitrary site.
function safeTarget(raw) {
  if (typeof raw !== 'string' || !raw.trim()) return '/?tab=messages';
  try {
    const url = new URL(raw, self.location.origin);
    if (url.origin === self.location.origin) {
      return url.pathname + url.search + url.hash;
    }
  } catch (_) { /* invalid URL */ }
  return '/?tab=messages';
}

self.addEventListener('push', (event) => {
  let data = {};
  try { data = event.data ? event.data.json() : {}; } catch (_) { /* plain-text payload */ }
  const title = typeof data.title === 'string' && data.title ? data.title.slice(0, 80) : 'AgentTalk';
  const body = typeof data.body === 'string' ? data.body.slice(0, 300) : '';
  event.waitUntil(self.registration.showNotification(title, {
    body,
    icon: '/icon-512.png',
    tag: typeof data.message_id === 'string' ? data.message_id : 'agenttalk',
    data: { url: safeTarget(data.url) },
  }));
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const target = safeTarget(event.notification.data && event.notification.data.url);
  event.waitUntil((async () => {
    const wins = await self.clients.matchAll({ type: 'window', includeUncontrolled: true });
    for (const win of wins) {
      if (new URL(win.url).origin !== self.location.origin) continue;
      await win.focus();
      win.postMessage({ type: 'open-messages' });
      return;
    }
    await self.clients.openWindow(target);
  })());
});
