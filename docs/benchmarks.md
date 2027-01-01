# Benchmarks

Measured on 1 January 2027 in a cloud machine with 4 virtual cores of an Intel Xeon at 2.1 GHz (AVX-512), 16 GB memory, Linux, Rust 1.100.1. The text
is the 30 sentences in `tools/eval_sentences.tsv`, 96.6 s of audio. One run each, so take differences of a few percent as noise.

Repeat them with `nusatts bench`. It needs about 15 s.

## Engine, one thread

The model in the repository has 3 bits since later that day. It is unpacked to 4 when it is loaded, so that only its size and loading time differ
from the column for 4 bits: 19.99 MB, and 26 ms.

| | 4 bits | 8 bits | f32 | 4 bits, AVX2 | 4 bits, no SIMD choice (SSE2) | 4 bits, static musl program |
|---|---|---|---|---|---|---|
| Model file | 24.86 MB | 42.16 MB | 161.58 MB | 24.86 MB | 24.86 MB | 24.86 MB |
| Loading | 12.5 ms | 19.4 ms | 96.7 ms | 12.2 ms | 12.9 ms | 16.6 ms |
| Memory after loading | 33.6 MB | 50.8 MB | 172.4 MB | 33.4 MB | 33.6 MB | 31.0 MB |
| Peak memory | 55.0 MB | 72.1 MB | 193.2 MB | 54.7 MB | 54.8 MB | 47.4 MB |
| Real-time factor | 0.118 | 0.085 | 0.115 | 0.136 | 0.569 | 0.130 |
| First audio, median (worst) | 84 (106) ms | 61 (83) ms | 81 (102) ms | 102 (131) ms | 422 (550) ms | 94 (118) ms |
| Whole sentence, median | 380 ms | 272 ms | 368 ms | 421 ms | 1,832 ms | 407 ms |
| CPU cores in use | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

The program was 7.3 MB then. With full duplex it is 7.6 MB (7.7 MB with static musl, 6.4 MB for ARM64).

With four sentences at a time the 4-bit model makes 33 s of audio a second on 3.8 cores, with a peak of 101 MB.

The PyTorch original on one thread of the same machine: 0.53 s to load, real-time factor 0.09 to 0.12, peak memory 734 MB.

## HTTP service

Four workers, 4-bit model, `POST /v1/audio/speech/stream`, clients on the same machine (`tools/load_http.py`):

| Clients at once | First audio, median (worst) | Whole answer, median (worst) | Seconds of audio a second |
|---|---|---|---|
| 1 | 87 (151) ms | 385 (619) ms | 8.5 |
| 2 | 84 (157) ms | 358 (614) ms | 16.7 |
| 4 | 85 (112) ms | 360 (636) ms | 33.3 |
| 8 | 448 (693) ms | 749 (1,138) ms | 33.5 |
| 16 | 1,230 (1,465) ms | 1,505 (1,915) ms | 33.1 |

None of the 480 requests was refused. Peak memory of the server was 96 MB. Beyond one client for each worker, requests wait.

Long texts need more, because the whole recording is kept until it is sent. With 2 workers and the longest text allowed (5,000 characters, 346 s
of audio, made in 43 s): 119 MB for one such request, 197 MB for two at once. Two such streams to clients that hardly read: 82 MB.

## Full duplex

Clients write 15 words a second as a language model does, listen to each answer (about 13 s) to its end, and interrupt every third one
(`cargo run --release -p nusatts-server --example duplex_load`). All begin within one second, which is the hard case. Two or so turns each, so the
figures are rough.

| Connections speaking at once | Workers | First sound, median (worst) | Longest gap in the sound | Peak memory |
|---|---|---|---|---|
| 1 | 4 | 88 (160) ms | none | 96 MB or less |
| 4 | 4 | 79 (136) ms | none | 96 MB |
| 8 | 4 | 80 (103) ms | none | not noted |
| 16 | 4 | 107 (1,039) ms | 2.5 s, in half of the answers | 95 MB |
| 16 | 16 | 125 (219) ms | 0.13 s, in 4 of 32 answers | 253 MB |
| 24 | 24 | 166 (492) ms | 1.5 s, in nearly all | 364 MB |

First sound is counted from the message that completes the first sentence. An interruption was answered within 6 ms in all runs, half of them
within 0.5 ms, on the same machine without a network between.

A worker speaks a sentence to its end, so with more speakers than workers some wait. For conversations give as many workers as people are spoken to
at once, up to about four for each core like these.

## Correctness

- Full duplex: the same text gives the same sound, byte for byte, sent whole, in sevens or one character at a time.

- Each stage of the f32 engine against PyTorch, on the same input: encoder within 3e-6, pitch within 2.4e-4 Hz, waveform within 1e-5.
- A stream is bit for bit the same as one pass, for blocks of 5 to 244 frames.
- Phonemes of 1,822 test lines: none differs from the original's. In a larger run of 36,030 lines one did: the original reads "1,940" as a year.
  Lines with words that are in no table (208 and 4,000) were left out of these counts.
- The ARM64 program in an emulator gives the same sentence as x86-64 within 9 of 32,767 steps.

## Not measured

- **Sound quality.** There was no listening test, and no speech recogniser or quality predictor was run. Scores in docs/research.md are the publisher's.
- Speed on ARM64 hardware. An emulator says nothing about it.
- The systemd units: their syntax was checked, they were never started.
- A small virtual server with shared cores. Expect it to be slower than this machine.
- Speed and memory of the other models in docs/research.md.
