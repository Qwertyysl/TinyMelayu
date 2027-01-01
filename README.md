# NUSATTS

Malaysian text to speech in Rust: Malay, Malaysian English and both mixed in one sentence. One program and one 20 MB model file, CPU only,
offline, with a command line and an HTTP API that streams.

```sh
cargo build --release
target/release/nusatts say -o hai.wav "Actually, aku rasa kita boleh buat benda ni dengan lebih baik."
target/release/nusatts serve            # http://127.0.0.1:8080
```

```sh
curl localhost:8080/v1/audio/speech -H 'content-type: application/json' -o hai.wav \
  -d '{"input":"Kau dah makan ke belum?","language":"ms","voice":"malay_female","format":"wav"}'
```

Full duplex: on one WebSocket, text goes in word by word while speech comes out, and the user can interrupt. Try it in a browser at
http://127.0.0.1:8080, and see [docs/api.md](docs/api.md#full-duplex). The server speaks but does not listen: speech recognition is not part of it.

| On 1 thread of a 2.1 GHz Xeon | 3-bit (in this repository) | 8-bit |
|---|---|---|
| Model file | 20.0 MB | 42.2 MB |
| Peak memory | 55 MB | 72 MB |
| Time to load | 26 ms | 19 ms |
| Real-time factor (lower is faster) | 0.12 | 0.08 |
| First audio when streaming, median | 84 ms | 61 ms |

The program itself is 7.6 MB, with no Python, PyTorch, ONNX Runtime or C++ behind it. The usual build links the system's C library, as Rust
programs do; a static build needs nothing at all ([docs/deployment.md](docs/deployment.md)). How this was measured, and the other figures:
[docs/benchmarks.md](docs/benchmarks.md). Recordings to listen to: [samples/](samples/).

## A page to try it on

[site/](site/) is a web page (in Malay) where you type and hear the voice at once. The engine runs in the browser as WebAssembly, so there is no
server and the text stays on the device. `.github/workflows/site.yml` puts it on GitHub Pages; how to turn that on is in
[docs/web.md](docs/web.md). On your own machine:

```sh
rustup target add wasm32-unknown-unknown
scripts/build-site.sh && python3 -m http.server -d target/site 8000      # http://localhost:8000
```

To talk with it, and interrupt it by speaking, `.github/workflows/talk.yml` runs speech recognition and a small Gemma 4 (1.3 GB, cut to Malay
and English), all in Rust, beside the page on a GitHub runner for a short test:
[docs/talk.md](docs/talk.md).

## The newest voice model

`scripts/get-model.sh` takes the newest published revision of the voice model, checks it, converts it and lets it speak before it replaces the
old one. `--check` only looks, and lists the publisher's newest models. `deploy/nusatts-update.timer` does this every night on a server.
The engine itself never uses the network. The model in this repository is from 1 January 2027.

## What it does not do

- **Nobody has rated the voice yet.** We checked that the Rust engine computes what the original does, and how far quantisation moves the
  numbers. That is no proof that it sounds natural or Malaysian. Listen to the samples first. The step from 4 to 3 bits was
  judged by one Malay listener on one text, who heard no difference. If you do, use `PRECISION=q4` or `PRECISION=q8` with `scripts/get-model.sh`.
- 5 to 15 MB was not reached at this quality. It needs a smaller network trained with the voice recordings, which are not public
  ([docs/compression.md](docs/compression.md)).
- Two Malaysian voices. There is no voice cloning. English is spoken with a Malaysian accent only.
- English words outside the 128,000-word table are read by learned rules, which get about half of them exactly right.
- ARM64: the program builds; the tests of the numeric core and one spoken sentence were checked in an emulator. It was never run, and its speed
  not measured, on a real ARM machine.
- The publisher calls the model a research preview, and its training recordings are private. Tell listeners that the speech is made by a machine.

## Documents

[Research: which model and why](docs/research.md) · [Architecture](docs/architecture.md) · [Compression](docs/compression.md) ·
[Benchmarks](docs/benchmarks.md) · [HTTP API](docs/api.md) · [Web page](docs/web.md) · [Installation on a server](docs/deployment.md) · [Development](docs/development.md)

Licence: Apache-2.0. Origins of the weights and word tables, with two points to check before a commercial release: [NOTICE](NOTICE).
