// For an app or its server: asks the language model (nusatts-talk) and speaks the answer (nusatts serve) while it is still being written.
//   AT=wss://my.domain TALK_KEY=... NUSATTS_API_KEY=... node scripts/talk-client.mjs "Ceritakan tentang Melaka" answer.wav
// On one machine, without a proxy: CHAT=ws://127.0.0.1:8090 VOICE=ws://127.0.0.1:8080 in place of AT. Needs Node 22.
import {writeFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';

const {AT, CHAT = AT, VOICE = AT, TALK_KEY, NUSATTS_API_KEY} = process.env;

// messages: [{role, content}, ...], as the model remembers nothing. onText(piece), onSound(Buffer: 16-bit, mono, 24 kHz) as they come.
// Returns {done, stop}: done is a promise of the whole text, null after stop(), which ends both at once. Empty your player then.
export function talk(messages, {onText = () => {}, onSound = () => {}, voice = 'malay_female'} = {}) {
  const speaker = new WebSocket(VOICE + '/v1/audio/speech/duplex', NUSATTS_API_KEY ? ['nusatts', 'key.' + NUSATTS_API_KEY] : []);
  speaker.binaryType = 'arraybuffer';
  const chat = new WebSocket(CHAT + '/chat'), early = [];
  const say = m => { const s = JSON.stringify(m); if (speaker.readyState === 1) speaker.send(s); else early.push(s); };
  let text = '', over = false, stop;
  const done = new Promise((ok, no) => {
    const end = (f, v) => { if (!over) { over = true; chat.close(); speaker.close(); f(v); } };
    stop = () => end(ok, null);
    say({type: 'config', voice, language: 'ms'});
    speaker.onopen = () => { for (const s of early) speaker.send(s); };
    speaker.onmessage = ({data}) => {
      if (over) return;
      if (typeof data !== 'string') return onSound(Buffer.from(data));
      const m = JSON.parse(data);
      if (m.type === 'done') end(ok, text);
      if (m.type === 'error') end(no, new Error('voice: ' + m.message));
    };
    chat.onopen = () => chat.send(JSON.stringify({key: TALK_KEY, messages}));
    chat.onmessage = ({data}) => {
      const m = JSON.parse(data);
      if (over) return;
      if (m.text) { text += m.text; onText(m.text); say({type: 'text', text: m.text}); }
      if (m.done) { finished = true; say({type: 'flush'}); }
      if (m.error) end(no, new Error('language model: ' + m.error));
    };
    let finished = false;
    chat.onclose = () => { if (!finished) end(no, new Error('language model: the connection ended')); };
    speaker.onclose = () => end(no, new Error('voice: the connection ended; is the key right?'));
  });
  return {done, stop};
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [question = 'Apa khabar?', file = 'answer.wav'] = process.argv.slice(2), began = performance.now(), sound = [];
  const since = () => ((performance.now() - began) / 1000).toFixed(2) + ' s';
  let written;
  const {done} = talk([
    {role: 'system', content: 'Jawab dalam Bahasa Melayu dengan ayat biasa yang pendek, tanpa senarai atau simbol.'},
    {role: 'user', content: question},
  ], {
    onText: t => { written = since(); process.stdout.write(t); },
    onSound: b => { if (!sound.length) process.stdout.write(`\n  [first sound after ${since()}]\n`); sound.push(b); },
  });
  await done;
  const pcm = Buffer.concat(sound), head = Buffer.alloc(44);
  head.write('RIFF', 0); head.writeUInt32LE(36 + pcm.length, 4); head.write('WAVEfmt ', 8); head.writeUInt32LE(16, 16); head.writeUInt16LE(1, 20);
  head.writeUInt16LE(1, 22); head.writeUInt32LE(24000, 24); head.writeUInt32LE(48000, 28); head.writeUInt16LE(2, 32); head.writeUInt16LE(16, 34);
  head.write('data', 36); head.writeUInt32LE(pcm.length, 40);
  writeFileSync(file, Buffer.concat([head, pcm]));
  console.log(`\nlast word written after ${written}, all sound after ${since()}: ${(pcm.length / 48000).toFixed(1)} s in ${file}`);
}
