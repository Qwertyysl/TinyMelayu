# Talking with the voice

The page can also hold a spoken conversation, in which you can interrupt it by speaking:

    your voice > text (Tiny-Malaysian-STT, 50 MB) > answer (Gemma 4 E2B cut to 1.5 GB) > voice (this project, 25 MB)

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

The page sends the microphone (16 kHz, echo cancelled by the browser) over a WebSocket to `scripts/ear.mjs`. Silero VAD finds speech there.

- As soon as someone speaks, the voice stops where it is. Half a second after they stop, their words are written down.
- Words: the answer that was being given ends, and the language model is told only as much of it as was heard. Then it answers the new words.
- A cough, a "hmm", or the voice's own words back from the loudspeaker: the voice goes on where it was. After hearing itself twice it no longer
  stops at a mere sound, only at words.
- Someone who pauses in the middle of a sentence and goes on before hearing any answer is taken to be saying one thing.

Checked with sound files played into a browser as its microphone. Not checked: a real microphone, a loudspeaker in the same room, phones,
Safari and Firefox.

## On your own machine

```sh
python3 -I scripts/trim-gemma.py gemma-4-E2B_q4_0-it.gguf models/gemma-ms-en.keep small.gguf
llama-server -m small.gguf -c 4096 -np 1 --jinja &                    # from llama.cpp, listens on 127.0.0.1:8080
npm install --no-save ws sherpa-onnx-node && scripts/build-site.sh
EAR=ear LLM_NAME="Gemma 4 E2B kecil" node scripts/talk.mjs            # http://127.0.0.1:8090
```

`ear` is a folder with the five files that the workflow fetches in "Fetch the speech recognition". Without `EAR` one can only type.

### What a server needs

Measured on an Intel Xeon at 2.1 GHz with AVX-512, 1 January 2027, one conversation. A cheap VPS with an older or shared processor is slower.

| | Memory | Processor |
|---|---|---|
| Language model (the small Gemma 4) | 2.5 GB, of which 1.4 GB is the model file | all threads it gets, only while it answers |
| Page, speech recognition | 0.3 GB | 0.1 s a question |
| Voice | none: it is made in the visitor's browser | none |
| The voice made on the server instead (`nusatts serve`) | 0.05 to 0.2 GB | about a tenth of a core while it speaks |

| Threads for the language model | First word | Tokens a second |
|---|---|---|
| 1 | 0.5 s | 9 |
| 2 | 0.3 s | 17 |
| 4 | 0.2 s | 28 |

With `--no-repack` the model needs 1.5 GB instead of 2.5 and is half as fast. Nothing uses the processor while nobody talks. `-np 1` answers one
person at a time; others wait.

A browser gives the microphone only to a page with HTTPS, so a server needs a domain and a proxy with a certificate in front of port 8090 (see
[deployment.md](deployment.md)). Set `TALK_KEY`, and leave port 8080 closed.

## The small Gemma 4

Others have made Gemma 4 smaller, but none that was found is made for Malay, and the two tried below were bad at it (1 January 2027). So this
project cuts Google's own 4-bit file
(`google/gemma-4-E2B-it-qat-q4_0-gguf`), which takes two seconds:

| | Google's file | Cut |
|---|---|---|
| Size | 3,350 MB | **1,455 MB** |
| Word pieces | 262,144 | 43,608 |
| Tokens a second, two threads of a 2.1 GHz Xeon, both at the same time | 10.9 | 16.9 |

Two thirds of the file is two tables with a row for each piece of a word, in about 140 languages. `scripts/trim-gemma.py` keeps the rows named in
`models/gemma-ms-en.keep`, unchanged, and leaves the rest of the network alone. The method is that of
[be-robot-gemma4-e2b-vien-gguf](https://huggingface.co/mk141121/be-robot-gemma4-e2b-vien-gguf), which did it for Vietnamese and English.

- **What stays:** pieces in Latin letters, digits and common signs that were frequent enough in Malaysian posts, forums and questions and their
  Malay and English translations (datasets of `mesolitica`), Malay Wikipedia or TinyStories, those in this page's instructions and in 50 answers
  of the full model, and every piece these are built from. 98 to 100% of the pieces in held-out text of those kinds are there.
- **Same answers:** 14 of 16 new questions got the same answer word for word as from the full file, at temperature 0. The other two were a
  Mandarin phrase, which the small one got wrong, and one choice of words.
- **What is lost:** other languages, Chinese, Tamil and Jawi script among them, and emoji. Choose "Gemma 4 E2B" in the workflow for those.

- **Another list:** `scripts/pick-pieces.py` makes one from your own text. This one used `80:` for Wikipedia and the questions about it, `20:` for
  posts, forums and their translations, `5:` for TinyStories, `3:` for the general questions, `1:` for the instructions and answers. Each 10,000
  pieces more are 86 MB; with half these numbers and less there are 56,500 pieces, 1.57 GB, and English and names lose half as much.

Others tried:

| File | Size | Malay |
|---|---|---|
| be-robot-gemma4-e2b-vien, Q4 (Vietnamese + English) | 1.40 GB | repeats itself without end |
| gemma-4-E2B-it-qat-mobile (unsloth) | 2.19 GB | Arabic and Cyrillic pieces inside words, wrong facts |
| the same, cut by this script | 0.98 GB | wrong words and sums, such as 23 + 56 = 48 |

## Speech recognition

[Scicom-intl/Tiny-Malaysian-STT-Transducer](https://huggingface.co/Scicom-intl/Tiny-Malaysian-STT-Transducer) (v8, Apache-2.0) for Malay, English
and the two mixed. Its makers report 11.6% of words wrong on a Malaysian benchmark, against 11.9% for Whisper large-v3. Here it wrote down six
sentences of this project's own voice, a far easier test than people, without a wrong word, in 0.05 to 0.09 s each.

## Which language model

Eleven were asked the same seven things in Malay, mixed Malay and English, and English (1 January 2027, 4-bit files, one answer each, read by
the developer's assistant and not by a panel). Speed is on two threads of a 2.1 GHz Xeon that ran a second model at the same time.

| Model | File | Tokens a second | Malay |
|---|---|---|---|
| **Gemma 4 E2B, QAT** (cut to 1.5 GB by default, see above) | 3.3 GB | 11.1 | natural, to the point |
| SEA-LION v5 E2B | 3.4 GB | 8 | natural, to the point |
| Qwen3.5 4B | 3.0 GB | 5.4 | mostly natural, slow |
| Malaysian Llama 3.2 3B | 2.2 GB | 6.2 | very colloquial; claimed to have checked a hotel booking |
| Qwen3.5 2B | 1.2 GB | 12 | wrong and odd answers |
| Sailor2 1B, LFM3 1.7B, Qwen3.5 0.8B, Malaysian Gemma 3 1B, Llama 3.2 1B and Qwen2.5 1.5B | 0.5 to 1.1 GB | 13 to 24 | often nonsense, Indonesian, or lists |

None of 1.2 GB or less could hold a conversation in Malay, which is why the model is not in the browser. The chosen one is still small: it gets
facts wrong, and it did not name Malaysia's capital when asked.
