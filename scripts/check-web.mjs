// Lets the WebAssembly engine speak in Node and compares it with the native program. They cannot agree to the last digit: even on one
// machine the instruction sets round differently (-56 to -69 dB).
//   node scripts/check-web.mjs engine.wasm model.ntts [program]
import {readFileSync} from 'node:fs';
import {execFileSync} from 'node:child_process';

const [wasm, model, program] = process.argv.slice(2);
let blocks = [], firstAt = 0, began = 0;
const {instance: {exports: x}} = await WebAssembly.instantiate(readFileSync(wasm), {page: {emit(p, n) {
  firstAt ||= performance.now() - began;
  blocks.push(new Float32Array(x.memory.buffer, p, n).slice());
  return 1;
}}});
const give = b => { const p = x.alloc(b.length); new Uint8Array(x.memory.buffer).set(b, p); return [p, b.length]; };
const call = (f, ...a) => {
  const ok = f(...a), r = new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.reply(), x.reply_len()));
  if (!ok) throw new Error(r);
  return r;
};
const text = s => give(new TextEncoder().encode(s));

let t = performance.now();
const info = JSON.parse(call(x.load, ...give(readFileSync(model))));
console.log(`load ${(performance.now() - t).toFixed(0)} ms; revision ${info.about.source.revision}`);

let bad = 0;
const config = {speed: 1, pitch: 0, pause: 1, seed: 7, whole: true};
for (const [voice, language, style, line] of [
  ['malay_female', 'ms', 'plain', 'Kau dah makan ke belum?'],
  ['malay_male', 'en-my', 'plain', 'Actually, aku rasa kita boleh buat benda ni dengan lebih baik.'],
  ['malay_female', 'ms', 'happy', 'Selamat pagi semua. Jumlah bayaran ialah RM1,250.50 untuk bulan Mac. Terima kasih banyak kerana datang!'],
]) {
  blocks = []; firstAt = 0; began = performance.now();
  call(x.begin, ...text(JSON.stringify({...config, voice, language, style})));
  call(x.feed, ...text(line));
  while (call(x.next, 1)) call(x.speak);
  const took = performance.now() - began, n = blocks.reduce((a, b) => a + b.length, 0);
  let out = `${(n / 24000).toFixed(2)} s, real-time factor ${(took / n * 24).toFixed(3)}, first sound ${firstAt.toFixed(0)} ms`;
  if (program) {
    const b = execFileSync(program, ['say', '--raw', '-o', '-', '-m', model, '-v', voice, '-l', language, '-s', style, line], {env: {...process.env, NUSATTS_ISA: 'plain'}, maxBuffer: 1 << 28});
    const want = new Int16Array(b.buffer, b.byteOffset, b.length / 2);
    let i = 0, off = 0, all = 0;
    for (const w of blocks) for (const v of w) { const u = want[i++] / 32767; off += (v - u) ** 2; all += u ** 2; }
    const db = want.length === n ? 10 * Math.log10(off / all) : Infinity;
    out += `, difference from the native program ${db.toFixed(0)} dB`;
    if (!(db < -30)) { bad++; out += ' <- TOO LARGE'; }
  }
  console.log(out);
}
console.log(`memory ${(x.memory.buffer.byteLength / 1e6).toFixed(0)} MB`);
process.exit(bad ? 1 : 0);
