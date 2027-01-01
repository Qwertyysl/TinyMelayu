# The web page

`site/` is a page to try the voice on. `scripts/build-site.sh` puts it, the engine as WebAssembly and the model into `target/site`, a folder of
plain files (25 MB) that any web server can serve. Engine and model are packed with gzip, which makes them 15% smaller without changing a bit of them;
the browser unpacks them.

## On GitHub Pages

1. In the repository: Settings > Pages > Build and deployment > Source: **GitHub Actions**.
2. Get `.github/workflows/site.yml` onto `main`. Every push to `main` then builds, checks and publishes the page; it can also be started by hand
   under Actions > Site > Run workflow. Other branches are built and checked only.

The address is `https://<owner>.github.io/<repository>/`. Every night the workflow also looks for a newer revision of the voice model and
publishes the page with it; if that model cannot be used, the page keeps the one in the repository. GitHub stops nightly runs of a public
repository after 60 days without a commit; one click under Actions starts them again.

## How it works

- `crates/nusatts-web` is the engine with a few plain functions around it. `site/worker.js` calls them in a Web Worker, one sentence at a time.
- A worker cannot listen while it computes, so the page interrupts it by ending it and starting another: 45 to 80 ms with the model
  already in memory.
- Text that is known in full sounds as `nusatts say` speaks it. Text sent word by word is spoken as the WebSocket service does.
- The model file is kept in the browser and fetched again only when it has changed.
- "Guna suara saya" uses the speech recognition of the browser, which Chrome does on Google's servers and Firefox does not have.
- Where the page runs as an artifact in claude.ai, it can also let Claude answer and speak the answers. On GitHub Pages it only reads
  text: an assistant there would need a server to keep its key. To talk with a small language model, see [talk.md](talk.md).

## Speed

Measured in Node 22 on one core of a 2.1 GHz Xeon, without FMA, which WebAssembly lacks:

| | Page | Program on the same machine |
|---|---|---|
| Real-time factor, one sentence | 0.40 to 0.45 | 0.12 |
| Real-time factor, three sentences | 0.56 | 0.15 |
| First sound, one sentence | 0.3 s | 0.08 s |
| First sound, three sentences | 1.0 s | 0.35 s |
| Memory of the engine | 56 MB | 55 MB |

The page shows the same figures for the device it runs on. On one too slow to keep up it holds sound back longer, and says so if there were gaps.
It has been tried in Chromium on Linux only: not on a phone, and not in Safari or Firefox.

`node scripts/check-web.mjs` lets the WebAssembly engine speak and compares it with the program: the difference is 47 to 82 dB below the speech.
