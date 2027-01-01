// Talks with a running scripts/talk.mjs as the page does, and measures it.   node scripts/check-talk.mjs [http://127.0.0.1:8090]
import {execFileSync} from 'node:child_process';
const at = process.argv[2] || 'http://127.0.0.1:8090', key = process.env.TALK_KEY;
const must = (ok, what) => { if (!ok) { console.error('FAILED: ' + what); process.exit(1); } };
function ask(messages, {k = key, cut = Infinity} = {}) {
  return new Promise((ok, no) => {
    const ws = new WebSocket(at.replace('http', 'ws') + '/chat'), t0 = performance.now(), r = {text: '', pieces: 0};
    ws.onopen = () => ws.send(JSON.stringify({key: k, messages}));
    ws.onmessage = e => { const m = JSON.parse(e.data); if (m.error) r.error = m.error; if (m.text) { r.first ??= performance.now() - t0; r.text += m.text; if (++r.pieces >= cut) ws.close(); } if (m.done) r.done = true; };
    ws.onclose = () => { r.ms = performance.now() - t0; ok(r); };
    ws.onerror = () => no(new Error('cannot connect'));
  });
}
const site = await (await fetch(at + '/site.json')).json();
must(site.llm?.name, 'site.json names the language model');
for (const p of ['/', '/app.js', '/' + site.wasm.file]) must((await fetch(at + p)).ok, p);
for (const p of ['/../Cargo.toml', '/..%2fCargo.toml', '/nothing']) must((await fetch(at + p)).status === 404, p + ' is not served');
if (key) { const r = await ask([{role: 'user', content: 'hai'}], {k: 'wrong'}); must(r.error === 'key' && !r.text, 'a wrong password is refused'); }
must((await ask([{role: 'tool', content: 'x'}])).error === 'bad', 'a bad message is refused');
const system = {role: 'system', content: 'Anda pembantu suara Malaysia yang mesra. Jawab dalam satu hingga tiga ayat pendek, teks biasa sahaja.'};
const talk = [system];
for (const q of ['Hai, apa khabar?', 'Aku lapar la. Cadangkan makanan kat Penang.', 'Yang mana satu paling pedas?']) {
  talk.push({role: 'user', content: q});
  const r = await ask(talk);
  must(r.done && r.pieces > 3, 'an answer in pieces: ' + JSON.stringify(r));
  talk.push({role: 'assistant', content: r.text});
  console.log(`> ${q}\n${r.text}\n  first word ${(r.first / 1000).toFixed(2)} s, ${((r.pieces - 1) / (r.ms - r.first) * 1000).toFixed(1)} tokens a second`);
}
if (site.llm.ear) { // said by this project's own voice, written down by the ear, answered by the model
  const say = text => { // 24 kHz to the 16 kHz of the ear
    const b = execFileSync('target/release/nusatts', ['say', '--raw', '-o', '-', text], {maxBuffer: 1e8, stdio: ['ignore', 'pipe', 'ignore']});
    const at = i => b.readInt16LE(2 * Math.min(i, b.length / 2 - 1)), out = Buffer.alloc(2 * (Math.floor(b.length / 3) + 16000)); // a second of silence after it
    for (let i = 0; i < Math.floor(b.length / 3) - 1; i++) { const x = i * 1.5, j = Math.floor(x); out.writeInt16LE(Math.round(at(j) + (at(j + 1) - at(j)) * (x - j)), 2 * i); }
    return out;
  };
  const hear = (pcm, k = key) => new Promise((ok, no) => {
    const ws = new WebSocket(at.replace('http', 'ws') + '/ear'), r = {};
    ws.onopen = () => ws.send(JSON.stringify({key: k}));
    ws.onmessage = e => {
      const m = JSON.parse(e.data); Object.assign(r, m.speech === false ? {} : m);
      if (m.ready) for (let i = 0; i < pcm.length; i += 2048) ws.send(pcm.subarray(i, i + 2048));
      if (m.heard !== undefined) ws.close();
    };
    ws.onclose = () => ok(r); ws.onerror = () => no(new Error('cannot connect'));
    setTimeout(() => ws.close(), 20000).unref();
  });
  if (key) must((await hear(Buffer.alloc(0), 'wrong')).error === 'key', 'the microphone asks for the password');
  const r = await hear(say('Siapa perdana menteri pertama Malaysia?'));
  must(r.speech && /perdana menteri pertama malaysia/i.test(r.heard), 'speech is written down: ' + JSON.stringify(r));
  const a = await ask([system, {role: 'user', content: r.heard}]);
  must(a.done, 'and answered');
  console.log(`> (spoken) ${r.heard}   written down in ${r.ms} ms\n${a.text}`);
}
const cut = await ask([system, {role: 'user', content: 'Ceritakan kisah panjang tentang Hang Tuah.'}], {cut: 5});
must(cut.pieces === 5, 'an answer can be cut short');
const t = performance.now(), next = await ask([system, {role: 'user', content: 'Okay, terima kasih.'}]);
must(next.done, 'and the next question is answered');
console.log(`after an interruption: first word ${(next.first / 1000).toFixed(2)} s`);
