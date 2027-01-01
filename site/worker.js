// The engine, away from the page so that the page never stalls. It cannot listen while it speaks a sentence, so the page interrupts it by
// ending this worker and starting another, which is ready in a fraction of a second.
let x, waiting = false, all = false, open = false;

const give = b => { const p = x.alloc(b.length); new Uint8Array(x.memory.buffer).set(b, p); return [p, b.length]; };
const text = s => give(new TextEncoder().encode(s));
const call = (f, ...a) => {
  const ok = f(...a);
  const r = new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.reply(), x.reply_len()));
  if (!ok) throw new Error(r);
  return r;
};

const does = {
  async load({module, model}) {
    const page = {emit(p, n) {
      const w = new Float32Array(x.memory.buffer, p, n).slice();
      postMessage({type: 'sound', w}, [w.buffer]);
      return 1;
    }};
    x = (await WebAssembly.instantiate(module, {page})).exports;
    postMessage({type: 'ready', info: JSON.parse(call(x.load, ...give(new Uint8Array(model))))});
  },
  begin({config}) { all = false; open = true; call(x.begin, ...text(JSON.stringify(config))); },
  text({text: t}) { call(x.feed, ...text(t)); go(); },
  flush() { all = true; go(); },
};

// one sentence, then a look at the messages that came in meanwhile
const again = new MessageChannel();
again.port1.onmessage = () => { waiting = false; attempt(step); };
function go() { if (!waiting) { waiting = true; again.port2.postMessage(0); } }

function step() {
  if (!open) return;
  const s = call(x.next, all ? 1 : 0);
  if (s) {
    if (/[\p{L}\p{N}[]/u.test(s)) {
      const t = performance.now();
      postMessage({type: 'sentence', text: s});
      call(x.speak);
      postMessage({type: 'spoken', ms: performance.now() - t});
    }
    go();
  } else if (all) { open = false; postMessage({type: 'done'}); }
}

async function attempt(f) {
  try { await f(); } catch (e) { open = false; postMessage({type: 'error', message: e.message || String(e)}); }
}
// in order: what comes while the engine is still being loaded waits for it
let last = Promise.resolve();
onmessage = e => { last = last.then(() => attempt(() => does[e.data.type](e.data))); };
