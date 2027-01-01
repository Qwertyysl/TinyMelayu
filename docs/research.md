# Which model, and why

State of 1 January 2027, from the files, model cards and licences on Hugging Face and GitHub. "Author" marks claims of a model's publisher
that we did not check. **We ran only Tiny-TTS.** Speed, memory and sound of the others were not measured, and no model here was rated by
listeners.

## Recommendation

**Scicom-intl/Tiny-TTS `xl`**, revision `9ead9b0c` (published 1 January 2027, the newest at the time). It is the only candidate that has all of:
Malaysian voices, Malay and Malaysian English mixed by design, a licence that allows commercial use, weights that can be quantised below
30 MB, and a network without autoregression that can run in Rust on one CPU thread.

| | Tiny-TTS `xl` |
|---|---|
| Network | text encoder, flow-matching prosody, pitch curve, ConvNeXt mel decoder, source-filter vocoder; phoneme input |
| Parameters | 49.2 M; 40.4 M are left after conversion |
| Files | 197 MB fp32, 71 MB int8 ONNX (author) |
| Voices | malay_female, malay_male (21 international ones are left out here) |
| Word error rate, Malay (author) | 4.81 %, recordings 9.42 % |
| Predicted opinion score, Malay (author) | 3.36, recordings 3.39 |
| The same, Malaysian English (author) | 9.85 % and 3.17 |
| Measured here (PyTorch, 1 thread) | real-time factor 0.09 to 0.12, peak memory 734 MB |
| Licence | Apache-2.0; the training recordings are private |

## Fields compared

"n.m." means not measured by us. Every model listed can be downloaded without asking. Size is the published weights; what an autoregressive
model needs in memory is at least that, plus its codec. Sound is the publisher's claim or unknown, because we rated none.

| Model | Parameters | Weights | RAM | Speed on a CPU | Malay with English in a sentence | Streaming | Training data | In Rust? |
|---|---|---|---|---|---|---|---|---|
| **Tiny-TTS `xl`** | 49.2 M | 203 MB | 734 MB in PyTorch, 55 MB here | 0.09 to 0.12 x real time | yes, by design | yes, built here | private | done |
| Malaysian-F5-TTS v2, v3 | n.m. | 1,349 MB | n.m. | n.m. | both languages in the data | by sentence only | Malaysian-Emilia, 15,631 h (v3) | possible, large |
| Malaysian-TTS 0.6B-v1 / 1.7B-v1 / 4B-v0.1 | 629 M / 1,787 M / 4,106 M | 2,517 / 7,148 / 16,422 MB | n.m. | n.m. | yes | possible, token by token | synthetic | possible, with the codec ported too |
| Multilingual-Expressive-TTS 0.6B / 1.7B | 663 M / 1,854 M | 2,651 / 7,417 MB | n.m. | n.m. | n.m.; English, Malay, Chinese, Tamil | possible | ExpressiveSpeech | as above |
| Qwen3-1.7B-Multilingual-TTS | 1,854 M | 7,417 MB | n.m. | n.m. | n.m. | possible | Multilingual-TTS, Emilia-YODAS, Malaysian-Emilia-v2 | as above |
| Malaysian-Dia 1.6B, Podcast-Dia | 1,611 M | 32,031 MB in the repository | n.m. | n.m. | Malay and English | possible | not stated | as above |
| Malaysian-orpheus-3b | 3,783 M | 7,566 MB | n.m. | n.m. | n.m. | possible | not stated | as above |
| malaysian-parler-tts tiny / mini | 317 M / 878 M | 1,266 / 3,511 MB | n.m. | n.m. | n.m. | possible | mesolitica/TTS | as above |
| mms-tts-zlm | 36 M | 145 MB | n.m. | n.m. | no | by sentence | not stated on the card | easy |
| kecil-tts-yati | 7.9 M | 8.5 MB | n.m. | n.m. | n.m. | n.m. | not checked | weights only in ONNX int8 |
| kucing-tts-seri | n.m. | 8.5 MB | n.m. | n.m. | n.m. | n.m. | not checked | weights only in ONNX int8 |
| kuih-tts-yana-rojak | n.m. | 9.3 MB | n.m. | n.m. | yes | n.m. | about 2,000 cloned recordings | weights only in ONNX int8 |

## Why not the others

| Model | Kind and size | Languages and voices | Licence | Why not |
|---|---|---|---|---|
| mesolitica/Malaysian-F5-TTS v2, v3 | flow-matching transformer, 1,349 MB (v2) | Malay, English, v3 also Mandarin; copies a reference recording | **CC-BY-NC-4.0** (data too) | no commercial use; size; several passes of a large transformer |
| mesolitica/Malaysian-TTS 0.6B-v1, 1.7B-v1, 4B-v0.1 | autoregressive language model, 2,517 MB (0.6B-v0.1), 7,149 MB (1.7B-v1); needs DistilCodec (1,625 MB) | Malay and English, several speakers | **none stated**; codec CC-BY-NC-4.0 | licence; size; normalised text only |
| Scicom-intl/Multilingual-(Expressive-)TTS 0.6B, 1.7B | autoregressive language model with a neural codec | many | none stated | licence; size |
| malaysia-ai/Qwen3-1.7B-Multilingual-TTS | autoregressive language model (March 2026) | many | none stated; part of its data descends from CC-BY-NC Emilia | licence; size |
| mesolitica Malaysian-Dia, Malaysian-Podcast-Dia 1.6B, orpheus 3b | autoregressive | Malay, English | none stated | licence; size |
| mesolitica/malaysian-parler-tts tiny, mini | autoregressive, 1,266 and 3,511 MB | Malay, English | none stated | licence; size |
| facebook/mms-tts-zlm | VITS, 145 MB, 16 kHz | Malay, 34 letters | CC-BY-NC-4.0 | licence; no English |
| mesolitica VITS voices, malay-VITS-multispeaker, MeloTTS-MS | VITS family, 145 to 622 MB | Malay | none stated | licence; older |
| Suarify/kecil-tts-yati | 8.5 MB int8 ONNX, 7.9 M parameters | Malay | CC-BY-4.0, word list CC-BY-SA | its author's predicted score is 2.28, and the male voice "sounds robotic"; "saya" ends in *a*, not in the Johor-Riau *ə* |
| Suarify/kucing-tts-seri | 8.5 MB int8 ONNX | Malay | Apache-2.0 | "not studio quality" (author); same final *a*; no original weights |
| Suarify/kuih-tts-yana-rojak | 9.3 MB int8 ONNX | Malay, English, Chinese | Apache-2.0 | trained on about 2,000 cloned recordings whose origin is unclear |
| Suarify/kapas-katijah | 0.55 MB | Malay | MIT | far smaller than anything natural |

The Suarify models meet the 5 to 15 MB target. The project prefers "a slightly larger natural-sounding model over an extremely small but
robotic model", which is why they were not taken. They are worth a listen if size matters more.

Looked at again later the same day, among the 400 newest models tagged as Malay speech: Tiny-TTS is still at the same revision.

| Newer | Size | Why not |
|---|---|---|
| nurfaizfoat/berbual-bm-v2.6 (30 December 2026) | 1.1 B parameters, 2.2 GB, 48 kHz; its speed is given on an RTX 4090 | CC-BY-NC-4.0, far too large for a browser or a small server |
| doktorsiapa/tinyvoca-ms-f2m2 (1 January 2027) | 21 MB ONNX | its card asks to keep it private until licence and consent of the voices are cleared |
| Suarify/kuih-tts v0.2 (30 December 2026) | 1 MB | smaller still than the 9 MB ones above |
| ZONOS3, VoxCPM2, Drama 3 | large multilingual models | not made for Malay; not run here |

The author of Berbual-BM measured words wrong in 50 Malay sentences with a speech recogniser: 2.3% for Tiny-TTS, 5.3% for Berbual-BM, 6.3% for
Microsoft's Yasmin, 10.1% for MMS. That is about clear words, not about sounding natural.

Data sets: mesolitica/Malaysian-TTS (75 GB) and v2 (319 GB) have no stated licence, are synthetic (made with F5-TTS) and include voices of named
people. Malaysian-Emilia is CC-BY-NC-4.0. None is a sound basis for training a commercial voice. The malaya-speech repository (MIT) holds training
code for several of the models above, no small Malay model that is newer.

## One bilingual model or two?

One. Its two Malaysian voices read Malay and English words in the same sentence with the same weights. Two models would double size and
memory and would need a cut at every change of language, which in Malaysian speech is often within a phrase.
