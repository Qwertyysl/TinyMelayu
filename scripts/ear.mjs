// The ear: finds speech in a stream of sound and writes it down. CPU only, for scripts/talk.mjs.
//   EAR=folder with encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx tokens.txt (Scicom-intl/Tiny-Malaysian-STT-Transducer) and silero_vad.onnx
// Needs the package sherpa-onnx-node.
import {createRequire} from 'node:module';
import {join} from 'node:path';

const RATE = 16000, WINDOW = 512;
const BEFORE = 0.3 * RATE, KEPT = 24 * RATE; // the detector opens a little late: the first sound is taken from what came before

export async function makeEar(dir) {
  const sherpa = createRequire(join(process.cwd(), 'x.js'))('sherpa-onnx-node');
  const model = n => join(dir, n);
  const writer = new sherpa.OfflineRecognizer({
    featConfig: {sampleRate: RATE, featureDim: 80},
    modelConfig: {transducer: {encoder: model('encoder.int8.onnx'), decoder: model('decoder.int8.onnx'), joiner: model('joiner.int8.onnx')}, tokens: model('tokens.txt'), numThreads: 2, provider: 'cpu'},
    decodingMethod: 'greedy_search',
  });
  let line = Promise.resolve(); // one piece of speech at a time
  const write = samples => line = line.catch(() => {}).then(async () => {
    const s = writer.createStream();
    s.acceptWaveform({sampleRate: RATE, samples});
    await writer.decodeAsync(s);
    return writer.getResult(s).text.trim();
  });

  // listen(tell) gives hear(Buffer of 16-bit samples at 16 kHz). tell({speech: true or false}) comes as soon as someone starts or stops, tell({heard: text}) about
  // half a second after they stop; the text is empty when it was a noise.
  return tell => {
    const vad = new sherpa.Vad({sileroVad: {model: model('silero_vad.onnx'), threshold: 0.5, minSpeechDuration: 0.2, minSilenceDuration: 0.5, maxSpeechDuration: 20, windowSize: WINDOW}, sampleRate: RATE, numThreads: 1}, 30);
    const past = new Float32Array(KEPT); // the last seconds, round and round
    let rest = new Float32Array(0), speech = false, heard = 0, ended = 0;
    return b => {
      const n = b.length >> 1, all = new Float32Array(rest.length + n);
      all.set(rest);
      for (let i = 0; i < n; i++) all[rest.length + i] = b.readInt16LE(2 * i) / 32768;
      let at = 0;
      for (; at + WINDOW <= all.length; at += WINDOW) {
        const piece = all.slice(at, at + WINDOW);
        for (const x of piece) past[heard++ % KEPT] = x;
        vad.acceptWaveform(piece);
        const now = vad.isDetected();
        if (now !== speech) tell({speech: now});
        speech = now;
        while (!vad.isEmpty()) {
          const {start, samples: found} = vad.front(false);
          vad.pop();
          const from = Math.max(ended, start - BEFORE, heard - KEPT, 0);
          ended = start + found.length;
          const samples = Float32Array.from({length: ended - from}, (_, i) => past[(from + i) % KEPT]);
          const t = performance.now();
          write(samples).then(text => tell({heard: text, seconds: samples.length / RATE, ms: Math.round(performance.now() - t)}), e => { console.error('ear:', e.message); tell({heard: ''}); });
        }
      }
      rest = all.slice(at);
    };
  };
}
