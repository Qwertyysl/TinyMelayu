# Talking with the voice

The page can also hold a spoken conversation, in which you can interrupt it by speaking:

    your voice > text (Tiny-Malaysian-STT, 50 MB) > answer (Gemma 4 E2B cut to 1.3 GB) > voice (this project, 20 MB)

Everything runs on a CPU. `.github/workflows/talk.yml` runs it on a GitHub runner for 15 to 60 minutes.

## On GitHub

1. Once: Settings > Secrets and variables > Actions > New repository secret, named `TALK_KEY`, with a password of at least 12 characters.
2. Get the workflow onto `main`; GitHub offers the button only then.
3. Actions > Talk > Run workflow. After some minutes the step "Open the page" shows a link ending in `trycloudflare.com`. Open it, type the password,
   press "Mula berbual" and allow the microphone. Headphones are best.

To end it early, cancel the run. Each session has a new link.

- **It is for short tests.** GitHub's terms allow its runners for testing the project in the repository, and not as a server for an application.
  So a session starts only by hand, one at a time, and ends by itself.
- **The link is not secret.** Anyone can read the log of a public repository. The page opens for everybody; the language model answers only with
  the password.
- **Messages, and the sound of the microphone** while it is open, pass through Cloudflare, which makes the link, to the runner. Nothing is kept there when the session ends. The voice itself is
  still made in your browser.

## How interrupting works

The page sends the microphone (16 kHz, echo cancelled by the browser) over a WebSocket to `/ear`. Silero VAD finds speech there.

- As soon as someone speaks, the voice stops where it is. Half a second after they stop, their words are written down.
- Words: the answer that was being given ends, and the language model is told only as much of it as was heard. Then it answers the new words.
- A cough, a "hmm", or the voice's own words back from the loudspeaker: the voice goes on where it was. After hearing itself twice it no longer
  stops at a mere sound, only at words.
- Someone who pauses in the middle of a sentence and goes on before hearing any answer is taken to be saying one thing.

Checked with sound files played into a browser as its microphone. Not checked: a real microphone, a loudspeaker in the same room, phones,
Safari and Firefox.

## On your own machine

One program does it all, in Rust: the page, the ear and the language model. Nothing else has to be installed.

```sh
cargo build --release && scripts/build-site.sh
scripts/get-ai.sh                     # fetches 3.4 GB, keeps 1.4; git does not hold the language model and the speech recognition
LLM=models/ai/small.gguf EAR=models/ai/ear LLM_NAME="Gemma 4 E2B kecil" target/release/nusatts-talk        # http://127.0.0.1:8090
```

Without `EAR` one can only type.
`TALK_KEY` is the password, `PORT` the port, `THREADS` how many processors the language model uses (all, if not given). After `LLM_IDLE` minutes
without a question (10) the language model's memory is given back; it is opened again when someone talks.

### From an app, speaking while the answer is written

The page already does this by itself. An app needs the voice from the server too: run `nusatts serve` beside `nusatts-talk`
([deployment.md](deployment.md)). `scripts/talk-client.mjs` passes each piece of the answer straight on to the voice's WebSocket, and gives the sound
back as it is made; it is both a program to try and a module to copy from. With a five-sentence answer the first sound came after 1.0 to 1.2 s,
while the last word was written after 4.3 to 5.7 s (model warm, two threads, the machine of the table below). Keep the keys on your own server,
not in the app.

### What a server needs

**Least: 2 processors (x86-64 with AVX2) and 2 GB of memory. Comfortable: 4 and 4 GB.** One conversation at a time; others wait.

Measured on 1 January 2027 on an Intel Xeon at 2.1 GHz with AVX-512 VNNI, the program held to so many processors, with this page's own
instructions, four questions in a row:

| Processors | First word of the answer | First phrase, which the voice can begin with | Tokens a second |
|---|---|---|---|
| 1 | 0.2 s | 0.3 to 1.6 s | 11 to 12 |
| 2 | 0.1 to 0.2 s | 0.3 to 0.7 s | 18 to 22 |
| 3 | 0.1 s | 0.2 to 0.6 s | 27 to 30 |
| 4 | 0.1 s | 0.2 to 0.6 s | 36 to 38 |

On a processor with AVX2 but without AVX-512, two of them make 10 to 14 tokens a second instead of 18 to 22. The uncut Gemma 4 E2B needs 1.8 GB
and makes 13 to 15. Cutting it (`trim`) works on a server with 2 GB: it keeps only 30 MB of its own in memory.

The first question of all takes 0.3 to 0.5 s longer, since the instructions are read then. To each answer come the half second of silence by
which the ear knows that someone has finished, 0.1 to 0.2 s of writing it down (up to 0.6 s when the language model is writing at that moment),
and the voice's own first sound in the visitor's browser (0.3 s, [web.md](web.md)).

Memory of the whole program is 1.3 GB, page, ear and language model together, and does not grow during a conversation. Before, with llama.cpp and
Node, it was 2.8 GB. When nobody has asked anything for ten minutes it falls to 0.1 GB, and the first word after that takes 0.5 s. Nothing uses the processor while nobody talks. The voice costs the server nothing: it is made in the visitor's browser.

More processors make answers faster, not better. A cheap VPS with an older or shared processor is slower than this table. On ARM the program works
but has no fast code for the language model, and is far too slow to talk with (about 1.6 tokens a second without vector instructions); use
llama.cpp there.

### The language model in Rust

`crates/nusatts-llm` reads Gemma 4 E2B from a GGUF file with Q4_0 layers, and nothing else. It was compared with llama.cpp on the same file:

- the same word pieces for 425 texts, and the same prompt for 26 conversations of up to 2,877 pieces;
- given the same text, the same next piece in 793 of 803 places; where they differ, both pieces were almost equally likely (at most 0.19 apart
  in log-probability). Left to write on their own, such near-ties make about 10 of 24 answers differ in wording, as they do between
  two settings of llama.cpp;
- 36 to 38 tokens a second against 30 to 32 with four threads, and 1.17 GB of memory against 2.5 GB.

The server part is in `crates/nusatts-talk`, the ear (Silero VAD and Tiny-Malaysian-STT, run with `rten`) in `crates/nusatts-ear`.

A browser gives the microphone only to a page with HTTPS, so a server needs a domain and a proxy with a certificate in front of port 8090 (see
[deployment.md](deployment.md)). Set `TALK_KEY`.

## The small Gemma 4

Others have made Gemma 4 smaller, but none that was found is made for Malay, and the two tried below were bad at it (1 January 2027). So this
project cuts Google's own 4-bit file
(`google/gemma-4-E2B-it-qat-q4_0-gguf`), which takes some seconds:

| | Google's file | Cut |
|---|---|---|
| Size | 3,350 MB | **1,334 MB** |
| Word pieces | 262,144 | 43,608 |
| Tokens a second, two threads of a 2.1 GHz Xeon | 13 to 15 | 18 to 22 |

Two thirds of the file is two tables with a row for each piece of a word, in about 140 languages. `nusatts-talk trim` keeps the rows named in
`models/gemma-ms-en.keep`. One of the two tables, and the small matrix beside it, are also rounded from 6 bits to 4; the rest of the network is left alone. The method is that of
[be-robot-gemma4-e2b-vien-gguf](https://huggingface.co/mk141121/be-robot-gemma4-e2b-vien-gguf), which did it for Vietnamese and English.

- **What stays:** pieces in Latin letters, digits and common signs that were frequent enough in Malaysian posts, forums and questions and their
  Malay and English translations (datasets of `mesolitica`), Malay Wikipedia or TinyStories, those in this page's instructions and in 50 answers
  of the full model, and every piece these are built from. 98 to 100% of the pieces in held-out text of those kinds are there.
- **Same answers:** the rounding changes little: given the same text, the next piece is llama.cpp's own choice (on the file without it) in 744 of 758
  places, against 748 without the rounding, and the others are near-ties. Before the rounding, 14 of 16 new questions got the same answer word for word as from the full file, at temperature 0. The other two were a
  Mandarin phrase, which the small one got wrong, and one choice of words.
- **What is lost:** other languages, Chinese, Tamil and Jawi script among them, and emoji. Choose "Gemma 4 E2B" in the workflow for those.

- **Another list:** `scripts/pick-pieces.py` makes one from your own text. This one used `80:` for Wikipedia and the questions about it, `20:` for
  posts, forums and their translations, `5:` for TinyStories, `3:` for the general questions, `1:` for the instructions and answers. Each 10,000
  pieces more are 63 MB; with half these numbers and less there are 56,500 pieces, 0.08 GB more, and English and names lose half as much.

Others tried:

| File | Size | Malay |
|---|---|---|
| be-robot-gemma4-e2b-vien, Q4 (Vietnamese + English) | 1.40 GB | repeats itself without end |
| gemma-4-E2B-it-qat-mobile (unsloth) | 2.19 GB | Arabic and Cyrillic pieces inside words, wrong facts |
| the same, cut by this script | 0.98 GB | wrong words and sums, such as 23 + 56 = 48 |

## What it can and cannot do here

Google's Gemma 4 E2B takes text, pictures and sound and answers in text; it can also think before it answers and call functions. **Here it only
reads and writes text.** Pictures and sound need further parts (encoders) that are in separate files and that `nusatts-llm` does not run, thinking
is off because it would delay the voice, and no functions are offered to it: it cannot look at the internet, the clock or your files.
Hearing and speaking are done by the two other models.

## Speech recognition

[Scicom-intl/Tiny-Malaysian-STT-Transducer](https://huggingface.co/Scicom-intl/Tiny-Malaysian-STT-Transducer) (v8, Apache-2.0) for Malay, English
and the two mixed. Its makers report 11.6% of words wrong on a Malaysian benchmark, against 11.9% for Whisper large-v3. Here it wrote down six
sentences of this project's own voice, a far easier test than people, without a wrong word, in 0.1 to 0.15 s each.

## Which language model

Eleven were asked the same seven things in Malay, mixed Malay and English, and English (1 January 2027, 4-bit files, one answer each, read by
the developer's assistant and not by a panel). Speed is with llama.cpp on two threads of a 2.1 GHz Xeon that ran a second model at the same time.

| Model | File | Tokens a second | Malay |
|---|---|---|---|
| **Gemma 4 E2B, QAT** (cut to 1.3 GB by default, see above) | 3.3 GB | 11.1 | natural, to the point |
| SEA-LION v5 E2B | 3.4 GB | 8 | natural, to the point |
| Qwen3.5 4B | 3.0 GB | 5.4 | mostly natural, slow |
| Malaysian Llama 3.2 3B | 2.2 GB | 6.2 | very colloquial; claimed to have checked a hotel booking |
| Qwen3.5 2B | 1.2 GB | 12 | wrong and odd answers |
| Sailor2 1B, LFM3 1.7B, Qwen3.5 0.8B, Malaysian Gemma 3 1B, Llama 3.2 1B and Qwen2.5 1.5B | 0.5 to 1.1 GB | 13 to 24 | often nonsense, Indonesian, or lists |

None of 1.2 GB or less could hold a conversation in Malay, which is why the model is not in the browser. The chosen one is still small: it gets
facts wrong, and it did not name Malaysia's capital when asked.
