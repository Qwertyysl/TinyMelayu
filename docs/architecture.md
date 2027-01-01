# Architecture

```
text -> normalise -> language of each word -> phonemes -> encoder -> prosody -> frames -> mel decoder -> vocoder -> speed, pitch, pauses -> WAV / PCM
        nusatts-phonemizer                                nusatts-inference                                                     nusatts-audio
```

| Crate | Holds |
|---|---|
| `nusatts-core` | the `.ntts` file format, matrix layers in f32, 8, 4 and 3 bits, kernels for AVX-512, AVX2, NEON and any CPU |
| `nusatts-phonemizer` | numbers, money, dates and abbreviations to words; Malay rules; English table and letter-to-sound rules; which word is which language |
| `nusatts-inference` | the networks, streaming, the choice among several readings of a long text, `Engine` |
| `nusatts-audio` | WAV and 16-bit samples |
| `nusatts-server` | the HTTP service |
| `nusatts-convert` | reads PyTorch files (without running the code in them), quantises, writes `.ntts` |
| `nusatts-cli` | the `nusatts` program |

**Phonemes.** Malay follows the Johor-Riau standard ("saya" ends in *ə*). English words come from a table of readings that the original model was
trained on. Words outside it are read by rules learned from that table: 51 % exactly right on held-out words, 66 % without stress.
Language tags change nothing in the voice, only how a word is read.

**Streaming.** Every convolution keeps the few frames it needs of the past and waits for the few it needs of the future, so a stream is
bit for bit the same as one pass. Text, rhythm and pitch of a sentence are computed first, then its sound in blocks.

**Full duplex** carries the state of a turn (random numbers, melodies used, whispering, loudness) from sentence to sentence. A connection takes a
worker only while a sentence is spoken. Nobody knows yet whether a second sentence follows, so the first is sampled like a lone one; the same
text sent in one request therefore sounds a little different.

**Long texts** are cut at sentences, and at commas or words past 40 words. From the second sentence on, several rhythms are drawn for each
and one is picked, so that sentences do not all sound alike.

**Memory.** Weights exist once. Quantised matrices are unpacked one narrow strip at a time during multiplication. Each worker has its own
buffers, about 15 MB.

**Threads.** A request runs on one thread. Several requests run side by side, one on each worker.

**Instruction sets** are chosen at start. `NUSATTS_ISA=avx2` or `plain` picks a smaller one. Without AVX2 or NEON it still runs faster than
real time here, about five times slower than with AVX-512.
