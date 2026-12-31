// Keeps Mishkat on the device, so that it opens without internet. The narration is not kept: it needs internet.
const CORE = 'mishkat-core-39167d097e29', VOICE = 'mishkat-voice-9486ddc8be46';
const files = ["./", "amiri-quran.woff2", "ayat.json", "examples.json", "frequent.json", "guide-more.json", "guide.json", "history.json", "icon-180.png", "icon-192.png", "icon-512.png", "juz30.json", "lists.json", "manifest.webmanifest", "pages.json", "quran.json", "roots.json", "srs.js", "suggest.json", "timeline.json", "tube.html", "uses-en.json", "uses.json", "wol-find.json", "wol.js", "words.json"];
const voice = ["recite-licences.txt", "recite-mic.js", "recite-ort.js", "recite-words.json", "recite.js", "recite.json", "recite.onnx", "recite.wasm"];
self.addEventListener('install', e => e.waitUntil(caches.open(CORE).then(c => c.addAll(files.map(f => new Request(f, { cache: 'reload' })))).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(l => Promise.all(l.filter(k => k.startsWith('mishkat-') && k !== CORE && k !== VOICE).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url), base = new URL('./', self.location).pathname;
  if (e.request.method !== 'GET' || u.origin !== self.location.origin || !u.pathname.startsWith(base) || e.request.headers.has('range')) return;
  const name = u.pathname.slice(base.length);
  if (e.request.mode === 'navigate' || name === 'index.html') return e.respondWith(caches.match('./', { cacheName: CORE }).then(r => r ?? fetch(e.request)));
  if (files.includes(name)) return e.respondWith(caches.match(name, { cacheName: CORE }).then(r => r ?? fetch(e.request)));
  if (voice.includes(name)) e.respondWith(caches.match(name, { cacheName: VOICE }).then(r => r ?? fetch(e.request)));   // kept only once the voice search is used, below
});
self.addEventListener('message', e => { if (e.data === 'keep-voice') e.waitUntil(caches.open(VOICE).then(async c => { for (const f of voice) if (!await c.match(f)) await c.add(f); }).catch(() => {})); });
