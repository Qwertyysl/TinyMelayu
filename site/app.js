'use strict';
{
const $ = id => document.getElementById(id);
const RATE = 24000;
const VOICES = {malay_female: 'Perempuan', malay_male: 'Lelaki'};
const STYLES = {plain: 'Biasa', happy: 'Gembira', excited: 'Teruja', sad: 'Sedih', angry: 'Marah', afraid: 'Takut', surprised: 'Terkejut', whisper: 'Berbisik', 'chuckling softly, amused': 'Ketawa kecil'};
const SOUNDS = {chuckle: 'Ketawa kecil', breathy_laugh: 'Ketawa', giggle_fit: 'Mengekek', wistful_sigh: 'Keluhan', relief_sigh: 'Keluhan lega', clears_throat: 'Berdehem', cough: 'Batuk', sharp_inhale: 'Tarik nafas', thinking_hmm: 'Hmm', yawn: 'Menguap', sniff: 'Hidung tersedu', tsk: 'Ck'};
const EXAMPLES = {
  'Borak': 'Kau dah makan ke belum? Jom lepak kedai mamak kejap, aku belanja teh tarik.',
  'Campur Inggeris': 'Actually, aku rasa kita boleh buat benda ni dengan lebih baik. Nanti I email you the details, okay?',
  'Nombor dan RM': 'Jumlah bayaran ialah RM1,250.50. Sila jelaskan sebelum 15 Mac 2027, pukul 5.30 petang.',
  'Berita': 'Kuala Lumpur, Jabatan Meteorologi Malaysia meramalkan hujan lebat di beberapa negeri di Pantai Timur sehingga hujung minggu ini.',
  'Manglish': 'Wah, this one damn nice lah! You want to tapau some for your family or not?',
};
// What the language model is told. A small one follows one language better than a rule about two, so the page looks at the question.
const PLAIN = 'markdown, senarai, emoji, pautan atau kurungan';
const MALAY = `Anda kawan orang Malaysia yang tengah bersembang dalam Bahasa Melayu. Jawapan anda terus dibacakan oleh enjin suara.
- Satu hingga tiga ayat yang bersambung elok, macam orang bercakap, bukan ayat putus-putus.
- Guna cakap harian, bukan bahasa surat atau buku: tak, nak, dah, je, kat, tu, ni, macam, sebab, pasal. Elakkan: adalah, ialah, merupakan, manakala, kerana, tidak, sahaja, kepada, beliau.
- Jangan letak la, lah, kan atau kot di hujung setiap ayat. Paling banyak sekali dalam satu jawapan. Perkataan Inggeris yang orang Malaysia biasa guna pun boleh.
- Teks biasa sahaja: tiada ${PLAIN}.
Kalau tak tahu, cakap tak tahu.
- Terus jawab. Jangan mula dengan oh, wah, hmm, eh atau aduh.
Contoh. Siapa P. Ramlee? "P. Ramlee tu pelakon dengan penyanyi lama. Filem dia memang best, sampai sekarang pun orang tengok lagi."
Contoh. Macam mana nak jimat duit? "Senang je, asingkan dulu duit simpanan masa dapat gaji. Yang lebih tu baru kau belanja."`;
const ENGLISH = `You are a Malaysian friend having a chat. Always answer in English, not in Malay. Your answer is read aloud by a voice engine.
- One to three sentences that flow, the way people talk.
- Only words to be spoken: no lists, emoji or links.
If you do not know, say so.`;
const isMalay = t => /\b(aku|saya|kau|awak|dia|kita|kami|apa|apakah|siapa|mana|kenapa|bila|macam|camne|berapa|nak|tak|tidak|dah|ada|boleh|yang|yg|ni|tu|ini|itu|kat|di|ke|dan|dengan|untuk|lah|je|tolong|cerita\w*|cuba|cadang\w*|terangkan|hai|khabar|betul|lagi|pasal|sebab|jom|okey|pulak?)\b/i.test(t);
const isEnglish = t => /\b(the|an?|is|are|am|was|do|does|did|can|could|will|would|should|what|who|where|when|why|how|you|your|my|me|i|hi|hello|tell|give|please|to|of|for|in)\b/i.test(t);
// the latest thing said that tells; 'okay' and 'thanks' do not
const brief = said => { const t = said.findLast(t => isMalay(t) || isEnglish(t)); return t && !isMalay(t) ? ENGLISH : MALAY; };

const store = {
  get(k) { try { return JSON.parse(localStorage.getItem('nusatts.' + k)); } catch { return null; } },
  set(k, v) { try { localStorage.setItem('nusatts.' + k, JSON.stringify(v)); } catch { /* not kept, then */ } },
};
const state = t => { $('state').textContent = t; };
const fail = t => { state(t); $('load').hidden = true; };
const number = (x, d = 1) => x.toLocaleString('ms-MY', {minimumFractionDigits: d, maximumFractionDigits: d});

// ---- the engine: a worker that is replaced when it is interrupted ----
let site, code, module, model, worker, ready, info;
let factor = 0.5; // seconds of work for a second of sound, as last measured here

async function fetched(url, size, seen) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const out = new Uint8Array(size), from = r.body.getReader();
  let n = 0;
  for (;;) {
    const {done, value} = await from.read();
    if (done) break;
    if (n + value.length > size) throw new Error(`${url}: saiz fail tidak sepadan`);
    out.set(value, n); n += value.length; seen?.(n);
  }
  if (n !== size) throw new Error(`${url}: muat turun terputus`);
  return out;
}

// the name of the model file changes with its content, so a kept copy is never an old one
async function kept(url, size, seen) {
  let box;
  try {
    box = await caches.open('nusatts-model');
    const old = await box.match(url);
    if (old) { const b = new Uint8Array(await old.arrayBuffer()); if (b.length === size) return b; }
  } catch { box = null; }
  const b = await fetched(url, size, seen);
  try { for (const k of await box?.keys() ?? []) await box.delete(k); await box?.put(url, new Response(b)); } catch { /* no room: it is fetched again next time */ }
  return b;
}

function start() {
  worker?.terminate();
  const w = worker = new Worker(code);
  ready = new Promise((yes, no) => {
    w.onmessage = ({data: m}) => {
      if (w !== worker) return;
      if (m.type === 'ready') { info = m.info; yes(); }
      else if (m.type === 'error' && !info) no(new Error(m.message));
      else hear[m.type]?.(m);
    };
    w.onerror = e => { e.preventDefault?.(); const why = new Error(e.message || 'worker tidak dapat dimulakan'); no(why); if (turn) hear.error(why); };
  });
  ready.catch(() => {});
  const copy = model.slice();
  w.postMessage({type: 'load', module, model: copy.buffer}, [copy.buffer]);
  return ready;
}

// ---- a turn: what is being spoken now ----
let audio, turn = null;
let held = false; // stopped for a moment, while someone else may be speaking

// whole: the melody is that of a text of several sentences as soon as a second one follows; more: added to the variation number
function begin(whole, more = 0) {
  interrupt();
  audio ??= new AudioContext();
  audio.resume();
  const c = config();
  c.seed = (c.seed + more) % 1000000;
  held = false;
  turn = {c, blocks: [], sentences: [], made: 0, work: 0, waiting: [], held: 0, sent: 0, at: 0, nodes: [], asked: 0, first: 0, done: false, gaps: 0, peaks: []};
  worker.postMessage({type: 'begin', config: {...c, whole}});
  $('said').replaceChildren();
  state('Menyediakan suara…');
  buttons();
}
const feed = text => { turn.asked ||= performance.now(); worker.postMessage({type: 'text', text}); };
const flush = () => { turn.asked ||= performance.now(); worker.postMessage({type: 'flush'}); };

const hear = {
  sentence(m) {
    if (!turn) return;
    const e = document.createElement('span');
    e.textContent = m.text.trim() + ' ';
    $('said').append(e);
    turn.sentences.push({text: m.text.trim(), start: turn.made, e});
  },
  sound({w}) {
    if (!turn) return;
    turn.blocks.push(w); turn.made += w.length / RATE;
    turn.waiting.push(w); turn.held += w.length / RATE;
    for (let i = 0; i < w.length; i += 480) { let p = 0; for (let j = i; j < Math.min(i + 480, w.length); j++) p = Math.max(p, Math.abs(w[j])); turn.peaks.push(p); }
    pump();
  },
  spoken({ms}) { if (turn) { turn.work += ms / 1000; if (turn.made) factor = turn.work / turn.made; } },
  done() {
    if (!turn) return;
    turn.done = true;
    if (!turn.made) { const t = turn; turn = null; t.over?.(); state('Tiada perkataan yang boleh disebut dalam teks itu.'); return buttons(); }
    pump(); keep(turn);
  },
  error(m) { const t = turn; if (t) { silence(t); turn = null; t.over?.(); } state('Enjin berhenti: ' + m.message); start().then(buttons, e => fail(e.message)); buttons(); },
};

// Sound is held back until there is enough not to run dry: little on a fast machine, more on a slow one.
function pump() {
  const t = turn;
  const dry = t.at < audio.currentTime + 0.01;
  const enough = (factor > 0.75 ? 1.5 : 0.25) * (t.sent ? 2 : 1);
  if (dry && t.held < enough && !t.done) return;
  for (const w of t.waiting.splice(0)) {
    const b = audio.createBuffer(1, w.length, RATE), n = audio.createBufferSource();
    b.copyToChannel(w, 0);
    n.buffer = b; n.connect(audio.destination);
    if (t.at < audio.currentTime + 0.01) {
      if (t.sent) t.gaps++; else { t.first = performance.now() - t.asked; if (!held) state(`Bunyi pertama ${Math.round(t.first)} ms ${t.slow ? 'selepas perkataan pertama dihantar' : 'selepas teks dihantar'}`); }
      t.at = audio.currentTime + 0.04;
    }
    n.start(t.at);
    n.place = [t.sent, t.at];
    n.onended = () => { t.nodes = t.nodes.filter(x => x !== n); if (t === turn) finish(); };
    t.nodes.push(n); t.at += b.duration; t.sent += b.duration;
  }
  t.held = 0;
}

function heard(t) {
  const now = t.nodes.filter(n => n.place[1] <= audio.currentTime).pop();
  return now ? now.place[0] + Math.min(audio.currentTime - now.place[1], now.buffer.duration) : t.nodes.length ? t.nodes[0].place[0] : t.sent;
}

const silence = t => { t.nodes.forEach(n => { n.onended = null; n.stop(); }); t.nodes = []; };

function finish() {
  const t = turn;
  if (!t.done || t.nodes.length || t.waiting.length) return;
  paint(); past(t); turn = null; last = {peaks: t.peaks, now: t.made, all: t.made}; draw();
  const gaps = t.gaps ? ` Terputus ${t.gaps} kali kerana peranti ini perlahan.` : '';
  state(`Selesai: ${number(t.made)} s suara dibuat dalam ${number(t.work)} s. Bunyi pertama ${Math.round(t.first)} ms.${gaps}`);
  buttons(); t.over?.();
}

// the clock of the sound stands still, so what was heard so far stays exact
function hold() { if (turn && !held) { held = true; audio.suspend(); } }
function go() { if (held) { held = false; audio.resume(); } }

function interrupt() {
  const t = turn;
  if (!t) return;
  paint();
  const h = audio ? heard(t) : 0;
  silence(t); if (h) past(t); turn = null; last = {peaks: t.peaks, now: h, all: t.made};
  t.cut?.(t.sentences.filter(s => s.start < h).map(s => s.text).join(' '));
  if (!t.done) start().then(buttons, e => fail(e.message));
  state(`Disampuk selepas ${number(h)} s`);
  draw(); buttons();
}

// ---- recordings of this visit ----
let downloads = null;
function wav(t) {
  const n = t.blocks.reduce((a, b) => a + b.length, 0), v = new DataView(new ArrayBuffer(44 + n * 2));
  const s = (at, x) => [...x].forEach((c, i) => v.setUint8(at + i, c.charCodeAt(0)));
  s(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); s(8, 'WAVEfmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, RATE, true); v.setUint32(28, RATE * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); s(36, 'data'); v.setUint32(40, n * 2, true);
  let at = 44;
  for (const b of t.blocks) for (const x of b) { v.setInt16(at, Math.round(Math.max(-1, Math.min(1, x)) * 32767), true); at += 2; }
  return new Blob([v], {type: 'audio/wav'});
}
let takes = 0;
function keep(t) {
  const blob = wav(t), url = URL.createObjectURL(blob), name = `nusatts-${++takes}.wav`;
  const li = document.createElement('li'), p = document.createElement('p'), small = document.createElement('small'), a = document.createElement('audio'), b = document.createElement('button');
  const text = t.sentences.map(s => s.text).join(' ');
  p.append(text.length > 140 ? text.slice(0, 140) + '…' : text, document.createElement('br'), small);
  small.textContent = [VOICES[t.c.voice] || t.c.voice, STYLES[t.c.style] || t.c.style, `laju ${number(t.c.speed, 2)}`, `nada ${number(t.c.pitch)}`, `variasi ${t.c.seed}`, `${number(t.made)} s`, `dibuat dalam ${number(t.work)} s`].join(', ');
  a.controls = true; a.preload = 'metadata'; a.src = url; a.setAttribute('aria-label', 'Rakaman ' + takes);
  a.onplay = () => { interrupt(); document.querySelectorAll('#takes audio').forEach(o => o !== a && o.pause()); };
  b.textContent = 'Simpan WAV';
  b.onclick = async () => {
    if (downloads) return downloads.save({filename: name, data: blob}).catch(() => state('Rakaman tidak disimpan.'));
    const l = document.createElement('a'); l.href = url; l.download = name; l.click();
  };
  if (window.claude?.use && !downloads) { b.hidden = true; b.className = 'save'; }
  li.append(p, a, b); li.url = url;
  $('takes').prepend(li); $('past').hidden = false;
  while ($('takes').children.length > 12) { URL.revokeObjectURL($('takes').lastChild.url); $('takes').lastChild.remove(); }
}

// ---- the picture: the sound of this turn, played part bright ----
let last = {peaks: [], now: 0, all: 0};
const quiet = matchMedia('(prefers-reduced-motion: reduce)');
function draw() {
  const c = $('wave'), k = devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight, g = c.getContext('2d');
  if (c.width !== Math.round(W * k) || c.height !== Math.round(H * k)) { c.width = W * k; c.height = H * k; }
  g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, W, H);
  const d = turn ? {peaks: turn.peaks, now: heard(turn), all: turn.made} : last;
  const bars = Math.floor(W / 7), each = Math.max(1, Math.ceil(d.peaks.length / bars));
  for (let i = 0; i < bars; i++) {
    let p = 0; for (let j = i * each; j < Math.min((i + 1) * each, d.peaks.length); j++) p = Math.max(p, d.peaks[j]);
    const h = Math.max(4, Math.min(1, p * 1.5) * H);
    g.fillStyle = d.all && i * each * 0.02 < d.now ? '#ffd23f' : '#ffffff8c';
    g.fillRect(i * 7, (H - h) / 2, 4, h);
  }
}
function paint() {
  const h = audio ? heard(turn) : 0;
  let now;
  for (const s of turn.sentences) { const on = s.start < h; s.e.className = on ? 'heard' : ''; if (on) now = s.e; }
  if (now && now !== turn.shown) { turn.shown = now; const b = $('said'); if (b.scrollHeight > b.clientHeight) b.scrollTop = now.offsetTop - b.offsetTop - 8; }
}
let slept = 0;
function frame(t) {
  requestAnimationFrame(frame);
  if (!turn || (quiet.matches && t - slept < 500)) return;
  slept = t; paint(); draw();
}
const size = new ResizeObserver(draw);

// ---- settings ----
const picked = n => document.querySelector(`input[name=${n}]:checked`)?.value;
const config = () => ({voice: picked('voice'), language: picked('language'), style: $('style').value, speed: +$('speed').value, pitch: +$('pitch').value, pause: +$('pause').value, seed: Math.min(999999, Math.max(0, Math.trunc(+$('seed').value) || 0))});
function shown() {
  $('speed-out').textContent = number(+$('speed').value, 2) + '×';
  $('pitch-out').textContent = number(+$('pitch').value) + ' semiton';
  $('pause-out').textContent = number(+$('pause').value) + '×';
}
function restore(c) {
  for (const n of ['voice', 'language']) { const e = [...document.getElementsByName(n)].find(x => x.value === c[n]); if (e) e.checked = true; }
  for (const n of ['style', 'speed', 'pitch', 'pause', 'seed']) if (c[n] !== undefined) $(n).value = c[n];
  if ($('style').selectedIndex < 0) $('style').value = 'plain';
  shown();
}
function options() {
  const v = Object.keys(info.voices), styles = info.voices[v[0]];
  $('voice').replaceChildren(...v.map((x, i) => {
    const l = document.createElement('label'), r = document.createElement('input'), s = document.createElement('span');
    Object.assign(r, {type: 'radio', name: 'voice', value: x, checked: !i}); s.textContent = VOICES[x] || x; l.append(r, s); return l;
  }));
  const order = Object.keys(STYLES);
  $('style').replaceChildren(...[...styles].sort((a, b) => (order.indexOf(a) + 99) % 99 - (order.indexOf(b) + 99) % 99).map(s => new Option(STYLES[s] || s, s)));
  for (const s of info.sounds) if (SOUNDS[s]) $('sound').add(new Option(SOUNDS[s], s));
  restore({style: 'plain', ...store.get('config')});
  const src = info.about.source || {}, rev = String(src.revision || '').slice(0, 8);
  $('model').textContent = `Model Tiny-TTS ${rev}`;
  $('about').textContent = `Model suara: Tiny-TTS oleh Scicom, semakan ${rev}, dimampatkan kepada ${number(model.length / 1e6)} MB (Apache-2.0). Kualiti suara ini belum dinilai oleh pendengar; penerbitnya menyifatkannya sebagai pratonton penyelidikan.`;
}

// ---- reading, listening, chatting ----
let who = 'Claude'; // the one who answers
let chat = false, sample = null, remote = false, thinking = null, writing = 0, ear = null;
const talk = []; // what was said, for Claude: {role, content}

function buttons() {
  const busy = !!turn || !!thinking;
  $('speak').disabled = !info; $('listen').disabled = !info; $('stop').disabled = !busy;
  $('speak').textContent = chat ? 'Hantar' : 'Cakap';
  if (site?.llm?.ear) { $('listen').textContent = mic ? 'Tutup mikrofon' : 'Mula berbual'; $('listen').setAttribute('aria-pressed', !!mic); }
}
function halt() { clearInterval(writing); writing = 0; thinking?.abort(); thinking = null; interrupt(); ear?.abort(); }

function read(text) {
  if (!text.trim()) return state('Tulis sesuatu dahulu.');
  halt(); begin(!$('slow').checked); turn.slow = $('slow').checked;
  if (!turn.slow) { feed(text); return flush(); }
  const words = text.match(/\S+\s*/g); // 15 words a second
  const mine = turn;
  writing = setInterval(() => {
    if (turn !== mine) { clearInterval(writing); return; }
    if (words.length) return feed(words.shift());
    flush(); clearInterval(writing); writing = 0;
  }, 67);
}

function line(who, text) { const p = document.createElement('p'); p.className = who; p.textContent = text; $('log').append(p); $('log').hidden = false; $('log').scrollTop = 1e9; return p; }

async function ask(text, spoken) {
  if (!text.trim()) return state('Tulis atau cakap sesuatu dahulu.');
  halt();
  // whoever goes on speaking before a word of the answer was heard is still saying the same thing
  if (spoken && talk.at(-1)?.unheard) { talk.pop(); text = talk.pop().content + ' ' + text; $('log').lastChild.remove(); $('log').lastChild.remove(); }
  talk.push({role: 'user', content: text.trim()}); const q = line('me', text.trim()); $('text').value = ''; store.set('chat', '');
  begin(true, talk.length - 1); // each answer with another melody
  const mine = turn, stop = thinking = new AbortController(), p = line('it', '…');
  const answer = {role: 'assistant', content: ''};
  // a turn that was cut short is remembered as far as it was heard, so that both speak of the same thing
  mine.cut = h => { answer.content = h || '(disampuk sebelum sempat bercakap)'; answer.unheard = !h; if (!talk.includes(answer)) talk.push(answer); p.textContent = h ? h + ' …' : '(disampuk)'; };
  state(who + ' sedang berfikir…'); buttons();
  let given = 0;
  const more = t => { if (turn === mine && t.length > given) { feed(t.slice(given)); given = t.length; } p.textContent = t; $('log').scrollTop = 1e9; };
  try {
    const all = talk.slice(-16); while (all[0].role !== 'user') all.shift();
    const me = brief(all.filter(m => m.role === 'user').map(m => m.content));
    const input = remote ? [{role: 'system', content: me}, ...all.map(({role, content}) => ({role, content}))] : all.map(({role, content}, i) => ({role, content: i ? content : me + '\n\nPengguna: ' + content}));
    const r = await sample(input, {signal: stop.signal, cache: false, onText: ({text, delta}) => { if (delta) more(text); }});
    if (turn !== mine) return;
    more(r.text); answer.content = r.text; talk.push(answer); flush();
  } catch (e) {
    if (turn === mine) {
      turn = null; silence(mine); start().then(buttons, x => fail(x.message));
      talk.pop(); p.remove(); q.remove(); $('text').value = text;
      if (['not_granted', 'sampling_disabled', 'not_declared', 'capability_disabled', 'capability_removed'].includes(e.code)) {
        mode(false); $('modes').hidden = true; $('text').value = text;
        state('Claude tidak dibenarkan di sini. Anda masih boleh mendengar teks anda sendiri.');
      } else state({rate_limited: 'Had penggunaan Claude sudah dicapai. Cuba lagi nanti.', refused: 'Claude menolak permintaan itu. Cuba tanya dengan cara lain.', session_expired: 'Log masuk semula ke Claude dahulu.', key: 'Kata laluan salah. Semak dan cuba lagi.', replaced: 'Soalan lain masuk dahulu. Cuba lagi.', gone: 'Sambungan terputus. Mungkin masa sesi sudah tamat.'}[e.code] || who + ' tidak dapat menjawab. Cuba lagi sebentar nanti.');
    }
  } finally { if (thinking === stop) thinking = null; buttons(); }
}
// the language model beside this page (scripts/talk.mjs), called as claude.ai's sample is
function beside(messages, {signal, onText}) {
  return new Promise((ok, no) => {
    const ws = new WebSocket(new URL('chat', location.href).href.replace(/^http/, 'ws'));
    const wrong = code => Object.assign(new Error(code), {code});
    let text = '';
    signal.addEventListener('abort', () => { ws.close(); no(wrong('cancelled')); });
    ws.onopen = () => ws.send(JSON.stringify({key: $('key').value, messages}));
    ws.onmessage = e => {
      const m = JSON.parse(e.data);
      if (m.text) { text += m.text; onText({text, delta: m.text}); } else if (m.done) ok({text}); else if (m.error) no(wrong(m.error));
    };
    ws.onclose = () => no(wrong('gone'));
  });
}
function besides() {
  who = site.llm.name; sample = beside; remote = true;
  document.querySelectorAll('.who').forEach(e => { e.textContent = who; });
  $('chat-note').textContent = ` Dalam mod berbual, mesej anda dihantar kepada ${who}, model bahasa kecil yang berjalan di pelayan halaman ini, bukan dalam pelayar anda. Ia kerap tersilap fakta; jangan bergantung pada jawapannya.`;
  $('modes').hidden = $('chat-note').hidden = false;
  if (site.llm.ear) {
    $('listen').hidden = false; $('listen').className = 'main'; $('speak').className = '';
    $('ear-note').textContent = ' Selepas anda menekan “Mula berbual”, bunyi daripada mikrofon dihantar kepada pelayan halaman ini untuk ditukar kepada teks, sehingga anda menutupnya. Ia tidak disimpan. Fon kepala membantu supaya suara ini tidak menyampuk dirinya sendiri.';
  }
  mode(true); if (site.llm.ear) state('Tekan Mula berbual dan cakap, atau taip.');
}
const say = t => chat ? ask(t) : read(t);

// ---- talking: the microphone stays open and whoever speaks interrupts the voice ----
// Runs in the sound thread: from the microphone's own rate to 16 kHz, 16 bits, 64 ms at a time.
const TAP = `registerProcessor('tap', class extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000; this.reach = Math.ceil(12 * this.step); this.at = this.reach;
    this.have = new Float32Array(2 * this.reach); this.at = this.reach; this.out = new Int16Array(1024); this.n = 0;
  }
  process([[x]]) {
    if (!x) return true;
    const {step, reach} = this, h = new Float32Array(this.have.length + x.length);
    h.set(this.have); h.set(x, this.have.length);
    while (this.at + reach < h.length) {
      let y = 0, all = 0;
      for (let i = Math.ceil(this.at - reach); i <= this.at + reach; i++) {
        const d = (i - this.at) / step, a = Math.PI * d * 0.92, k = (Math.abs(a) < 1e-6 ? 1 : Math.sin(a) / a) * (0.5 + 0.5 * Math.cos(Math.PI * d / 12.01));
        y += k * (h[i] || 0); all += k;
      }
      this.out[this.n++] = Math.max(-1, Math.min(1, y / all)) * 32767;
      if (this.n === this.out.length) { this.port.postMessage(this.out.slice().buffer); this.n = 0; }
      this.at += step;
    }
    const drop = Math.max(0, Math.floor(this.at) - reach - 1);
    this.have = h.slice(drop); this.at -= drop;
    return true;
  }
});`;
let mic = null; // {stream, ws, nodes}
const words = t => t.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
// Is this the voice itself, come back through the microphone? Most of its words in the order just spoken; fewer than three words only if it
// has heard itself before. The end of an answer comes back after the answer is over, so that is remembered for a while.
let before = {sentences: [], at: -1e9};
const past = t => { before = {sentences: t.sentences, at: performance.now()}; };
function echo(text, again) {
  const near = performance.now() - before.at < 3000 ? before.sentences : [];
  const a = words(text), b = words([...near, ...turn?.sentences ?? []].map(s => s.text).join(' '));
  if (!a.length || (a.length < 3 && !again)) return false;
  let best = new Array(b.length + 1).fill(0); // the longest run of words common to both, gaps allowed
  for (const w of a) { const row = [0]; for (let j = 0; j < b.length; j++) row.push(b[j] === w ? best[j] + 1 : Math.max(best[j + 1], row[j])); best = row; }
  return best[b.length] >= 0.7 * a.length;
}

async function talking() {
  if (mic) return hush('Mikrofon ditutup.');
  if (!navigator.mediaDevices?.getUserMedia) return state('Pelayar ini tidak memberi halaman ini mikrofon.');
  const m = mic = {echoes: 0};
  mode(true); halt(); audio ??= new AudioContext(); audio.resume(); buttons();
  try {
    state('Membuka mikrofon…');
    // a clock of its own, since that of the voice is stopped when the voice is interrupted; made here, while the press of the button counts
    m.clock = new AudioContext(); m.clock.resume();
    m.stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1}});
    if (mic !== m) return m.stream.getTracks().forEach(t => t.stop());
    const tap = URL.createObjectURL(new Blob([TAP], {type: 'text/javascript'}));
    await m.clock.audioWorklet.addModule(tap); URL.revokeObjectURL(tap);
    if (mic !== m) return;
    const from = m.clock.createMediaStreamSource(m.stream), node = new AudioWorkletNode(m.clock, 'tap', {numberOfOutputs: 0});
    const ws = m.ws = new WebSocket(new URL('ear', location.href).href.replace(/^http/, 'ws'));
    node.port.onmessage = e => { if (m.ready && ws.readyState === 1 && ws.bufferedAmount < 64000) ws.send(e.data); };
    from.connect(node); m.nodes = [from, node];
    m.stream.getTracks()[0].onended = () => { if (mic === m) hush('Mikrofon terputus.'); };
    ws.onopen = () => ws.send(JSON.stringify({key: $('key').value}));
    ws.onmessage = e => { if (mic === m) noticed(m, JSON.parse(e.data)); };
    ws.onclose = () => { if (mic === m) hush('Sambungan mikrofon terputus. Mungkin masa sesi sudah tamat.'); };
  } catch (e) {
    if (mic === m) hush({NotAllowedError: 'Mikrofon tidak dibenarkan. Benarkan dalam tetapan pelayar, atau taip sahaja.', NotFoundError: 'Tiada mikrofon dijumpai.'}[e.name] || 'Mikrofon tidak dapat digunakan: ' + e.message);
  }
}
function hush(why) {
  const m = mic; mic = null;
  m?.ws?.close(); m?.stream?.getTracks().forEach(t => { t.onended = null; t.stop(); }); m?.clock?.close();
  go(); state(why); buttons();
}
function noticed(m, {ready, speech, heard: text, error}) {
  if (error) return hush({key: 'Kata laluan salah. Semak dan cuba lagi.', replaced: 'Mikrofon lain sedang digunakan.'}[error] || 'Pengecaman suara gagal.');
  if (ready) { m.ready = true; return state('Saya dengar. Cakaplah bila-bila masa, termasuk semasa saya bercakap.'); }
  if (speech !== undefined) {
    m.speaking = speech;
    if (!speech) return;
    // the voice stops at once, unless it has been hearing itself: then only words that are not its own stop it
    if (m.echoes < 2 || !turn?.sent) hold();
    if (!turn || held) state('Mendengar…');
    return;
  }
  const own = text && echo(text, m.echoes > 0);
  if (own && ++m.echoes === 2) state('Saya terdengar suara sendiri. Fon kepala akan membantu.');
  if (!text || own || (turn && /^(h+m+|m+|u+h+|e+h+|a+h+)\W*$/i.test(text))) { const was = held; go(); if (!turn) state('Saya dengar. Cakaplah…'); else if (was) state('Menyambung…'); return; }
  ask(text, true);
  if (m.speaking) hold(); // not finished yet
}

function mode(on) {
  if (on === chat) return;
  halt(); if (!on && mic) hush('');
  chat = on;
  $('mode-chat').setAttribute('aria-pressed', on); $('mode-read').setAttribute('aria-pressed', !on);
  $('text-label').textContent = on ? 'Mesej anda' : 'Teks untuk dibaca';
  store.set(on ? 'text' : 'chat', $('text').value); $('text').value = store.get(on ? 'chat' : 'text') || '';
  $('text').placeholder = on ? 'Contoh: cadangkan tempat makan best di Ipoh' : '';
  for (const i of ['examples', 'sound']) $(i).hidden = on;
  $('slow').parentElement.hidden = on; $('log').hidden = !on || !talk.length;
  $('key-row').hidden = !on || !site?.llm?.key;
  state(on ? `${who} menjawab, suara ini membacakannya.` + (remote ? '' : ' Mesej dihantar kepada Claude.') : 'Sedia'); buttons();
}

const Ear = window.SpeechRecognition || window.webkitSpeechRecognition;
function listen() {
  if (ear) return ear.stop();
  halt(); audio ??= new AudioContext(); audio.resume();
  const e = ear = new Ear();
  let got = '', why = '';
  e.lang = picked('language') === 'ms' ? 'ms-MY' : 'en-MY'; e.interimResults = true;
  e.onresult = r => { got = [...r.results].map(x => x[0].transcript).join(' '); $('text').value = got; };
  e.onerror = x => { why = {'not-allowed': 'Mikrofon tidak dibenarkan di sini. Anda masih boleh menaip.', 'service-not-allowed': 'Pengecaman suara tidak tersedia di sini. Anda masih boleh menaip.', 'audio-capture': 'Tiada mikrofon dijumpai.', 'no-speech': 'Tiada suara didengar.', network: 'Pengecaman suara tidak dapat dihubungi.', aborted: ' '}[x.error] || 'Pengecaman suara gagal: ' + x.error; };
  e.onend = () => { if (ear !== e) return; ear = null; $('listen').textContent = 'Guna suara saya'; if (why) state(why); else if (got) say(got); else state('Tiada suara didengar.'); };
  try { e.start(); } catch (x) { ear = null; return state('Mikrofon tidak dapat digunakan: ' + x.message); }
  $('listen').textContent = 'Siap'; state('Saya dengar. Cakaplah…');
}

// ---- wiring ----
$('speak').onclick = () => say($('text').value);
$('stop').onclick = () => { halt(); if (talk.length) talk.at(-1).unheard = false; };
$('listen').onclick = () => site?.llm?.ear ? talking() : listen(); $('listen').hidden = !Ear;
$('text').onkeydown = e => { if (e.key === 'Enter' && !e.isComposing && !$('speak').disabled && (chat ? !e.shiftKey : e.ctrlKey || e.metaKey)) { e.preventDefault(); say($('text').value); } };
$('text').oninput = () => store.set(chat ? 'chat' : 'text', $('text').value);
$('mode-read').onclick = () => mode(false); $('mode-chat').onclick = () => mode(true);
$('examples').replaceChildren(...Object.entries(EXAMPLES).map(([k, t]) => { const b = document.createElement('button'); b.textContent = k; b.onclick = () => { $('text').value = t; store.set('text', t); if (info) read(t); }; return b; }));
$('sound').onchange = () => {
  const t = $('text'), s = `[${$('sound').value}] `; $('sound').value = '';
  t.setRangeText(s, t.selectionStart, t.selectionEnd, 'end'); t.focus(); t.oninput();
};
$('set').oninput = () => { shown(); store.set('config', config()); };
$('set').onsubmit = e => e.preventDefault();
$('dice').onclick = () => { $('seed').value = Math.floor(Math.random() * 1000000); $('set').oninput(); };
$('reset').onclick = () => { restore({voice: Object.keys(info?.voices || {})[0], language: 'ms', style: 'plain', speed: 1, pitch: 0, pause: 1, seed: 7}); $('set').oninput(); };
const old = store.get('text'); if (old) $('text').value = old;
shown(); size.observe($('wave')); requestAnimationFrame(frame);

(async () => {
  try {
    if (typeof WebAssembly !== 'object') throw new Error('pelayar ini tidak menyokong WebAssembly');
    const r = await fetch('site.json', {cache: 'no-cache'});
    if (!r.ok) throw new Error('site.json: ' + r.status);
    site = await r.json();
    const total = site.wasm.size + site.model.size, got = {wasm: 0, model: 0};
    const seen = k => n => { if ($('load').hidden) return; got[k] = n; // after a failure its message stays
      const d = got.wasm + got.model; $('load').value = d / total; state(`Memuat turun enjin dan model suara: ${number(d / 1e6, 0)} daripada ${number(total / 1e6, 0)} MB`); };
    // from a blob, since a page in a sandboxed frame may not start a worker from an address
    const own = await fetch('worker.js', {cache: 'no-cache'});
    if (!own.ok) throw new Error('worker.js: ' + own.status);
    code = URL.createObjectURL(new Blob([await own.text()], {type: 'text/javascript'}));
    const [engine, weights] = await Promise.all([fetched(site.wasm.file, site.wasm.size, seen('wasm')), kept(site.model.file, site.model.size, seen('model'))]);
    state('Menghidupkan enjin…');
    try { module = await WebAssembly.compile(engine); } catch (e) { throw new Error('pelayar ini tidak dapat menjalankan enjin (perlu WebAssembly SIMD): ' + e.message); }
    model = weights;
    await start();
    options(); $('load').hidden = true; state('Sedia. Tekan Cakap.'); buttons();
    if (site.llm) besides();
  } catch (e) { fail('Halaman tidak dapat dimulakan: ' + e.message); }
})();

// inside claude.ai the page can also ask Claude and save files; elsewhere there is no window.claude
if (window.claude?.use) {
  claude.use('sample').then(s => { if (s) { sample = s; $('modes').hidden = $('chat-note').hidden = false; } }, () => {});
  claude.use('downloads').then(d => { downloads = d; if (d) document.querySelectorAll('.save').forEach(b => { b.hidden = false; }); }, () => {});
}
}
