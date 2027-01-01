// Serves the web page together with a language model, so that one can talk with the voice: the page speaks, the model answers.
//   node scripts/talk.mjs [folder]      [target/site]
// Needs a llama-server at LLM (http://127.0.0.1:8080) and the package ws. PORT (8090), LLM_NAME (shown on the page).
// EAR: a folder with the speech recognition (see ear.mjs); with it one can talk to the page and interrupt it by speaking.
// TALK_KEY: the password that /chat and /ear ask for. Set it whenever anyone but you can reach the port; the page itself is open to all.
// The answer goes over a WebSocket, since Cloudflare's quick tunnels do not carry server-sent events.
import {createServer} from 'node:http';
import {createHash, timingSafeEqual} from 'node:crypto';
import {readFileSync, readdirSync} from 'node:fs';
import {createRequire} from 'node:module';
import {join, extname} from 'node:path';
import {makeEar} from './ear.mjs';

const {WebSocketServer} = createRequire(join(process.cwd(), 'x.js'))('ws');
const dir = process.argv[2] || 'target/site', LLM = process.env.LLM || 'http://127.0.0.1:8080', KEY = process.env.TALK_KEY || '';
const listen = process.env.EAR ? await makeEar(process.env.EAR) : null;
const TYPES = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.woff2': 'font/woff2', '.txt': 'text/plain; charset=utf-8'};

// only what was in the folder at the start is served, by exact name
const files = new Map(readdirSync(dir, {withFileTypes: true}).filter(f => f.isFile()).map(f => ['/' + f.name, readFileSync(join(dir, f.name))]));
files.set('/site.json', Buffer.from(JSON.stringify({...JSON.parse(files.get('/site.json')), llm: {name: process.env.LLM_NAME || 'AI', key: !!KEY, ear: !!listen}})));
const http = createServer((q, r) => {
  const path = q.url.split('?')[0], name = path === '/' ? '/index.html' : path, body = files.get(name);
  if (!body || !['GET', 'HEAD'].includes(q.method)) return r.writeHead(404).end();
  const fixed = /^\/(engine|model)-/.test(name);
  r.writeHead(200, {'Content-Type': TYPES[extname(name)] || 'application/octet-stream', 'Content-Length': body.length, 'Cache-Control': fixed ? 'public, max-age=31536000, immutable' : 'no-cache', 'X-Content-Type-Options': 'nosniff'});
  r.end(q.method === 'HEAD' ? undefined : body);
});

const digest = s => createHash('sha256').update(String(s)).digest();
const good = m => Array.isArray(m) && m.length > 0 && m.length <= 20 && m.every(x => ['system', 'user', 'assistant'].includes(x?.role) && typeof x.content === 'string') && m.reduce((n, x) => n + x.content.length, 0) <= 8000;
let current = null; // one answer at a time: a newer question ends the one before

const sender = ws => o => { if (ws.readyState === 1) ws.send(JSON.stringify(o)); };
async function allowed(ws, ask) {
  if (!KEY || timingSafeEqual(digest(ask.key), digest(KEY))) return true;
  await new Promise(r => setTimeout(r, 1000));
  sender(ws)({error: 'key'}); ws.close();
  return false;
}

async function answer(ws, ask) {
  const send = sender(ws);
  if (!await allowed(ws, ask)) return;
  if (!good(ask.messages)) { send({error: 'bad'}); return ws.close(); }
  current?.abort();
  const stop = current = new AbortController();
  ws.on('close', () => stop.abort());
  try {
    const r = await fetch(LLM + '/v1/chat/completions', {method: 'POST', signal: stop.signal, headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({messages: ask.messages, stream: true, max_tokens: 200, temperature: 0.7, top_p: 0.9, chat_template_kwargs: {enable_thinking: false}})});
    if (!r.ok) throw new Error('the language model answered ' + r.status);
    let rest = '';
    for await (const t of r.body.pipeThrough(new TextDecoderStream())) {
      const lines = (rest + t).split('\n'); rest = lines.pop();
      for (const l of lines) {
        if (!l.startsWith('data: ') || l.startsWith('data: [')) continue;
        const text = JSON.parse(l.slice(6)).choices?.[0]?.delta?.content;
        if (text) send({text});
      }
    }
    send({done: true});
  } catch (e) {
    if (!stop.signal.aborted) console.error(e.message);
    send({error: stop.signal.aborted ? 'replaced' : 'failed'});
  } finally { if (current === stop) current = null; ws.close(); }
}

// the microphone: {key}, then 16-bit samples at 16 kHz. Nothing of it is kept.
let hearing = null; // one microphone at a time: a newer one ends the one before
async function hear(ws, ask) {
  if (!listen) return ws.close();
  let hears = null, room = 32000 * 5; // no more than five seconds ahead of the clock, or someone is not sending a microphone
  const t0 = performance.now();
  ws.on('message', (b, binary) => {
    if (!binary || !hears) return;
    room -= b.length;
    if (room + (performance.now() - t0) * 32 < 0) return ws.close();
    hears(b);
  });
  if (!await allowed(ws, ask) || ws.readyState !== 1) return;
  if (hearing) { sender(hearing)({error: 'replaced'}); hearing.close(); }
  hearing = ws;
  ws.on('close', () => { hears = null; if (hearing === ws) hearing = null; });
  hears = listen(sender(ws));
  sender(ws)({ready: true});
}

const wss = new WebSocketServer({noServer: true, maxPayload: 65536});
const ways = {'/chat': answer, '/ear': hear};
http.on('upgrade', (q, socket, head) => {
  const way = ways[q.url.split('?')[0]];
  if (!way || wss.clients.size >= 16) return socket.destroy();
  wss.handleUpgrade(q, socket, head, ws => {
    const late = setTimeout(() => ws.close(), 10000); // who connects must ask
    ws.on('error', () => {});
    ws.on('close', () => clearTimeout(late));
    ws.once('message', m => {
      clearTimeout(late);
      let ask; try { ask = JSON.parse(m); } catch { /* answered as bad */ }
      way(ws, ask || {});
    });
  });
});
http.listen(+process.env.PORT || 8090, '127.0.0.1', () => console.log(`the page is at http://127.0.0.1:${http.address().port}${KEY ? '' : ' (no password)'}`));
