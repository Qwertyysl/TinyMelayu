# Compression

| Step | Size | What changes |
|---|---|---|
| Original, fp32 | 203 MB on disk (acoustic model and vocoder) | reference |
| Training-only layers dropped, conditions computed beforehand, two voices | 161.6 MB | rounding only |
| 8-bit weights | 42.2 MB | see below |
| 4-bit weights, fitted | 24.9 MB | see below |
| **3-bit weights, fitted** (default) | **20.0 MB** | see below |

**Conditions computed beforehand.** The layers that turn voice, language, style and time step into scales and shifts hold 9 million parameters
and only ever see a few inputs. Their outputs are stored instead.

**Weights.** 8 bits: a scale for each output. 4 bits: a scale for 32 weights, and the weights are rounded one input after another so that the next
ones make good the error (GPTQ), on the inputs seen while the full model speaks the 48 sentences in `crates/nusatts-convert/data`. None of these
is a test sentence. 3 bits: the same with eight values instead of sixteen; in memory they take 4 bits, so that only the file is smaller.
Norms, biases and tiny layers stay in fp32, the last layer of decoder and vocoder in 8 bits.

## What it costs

`nusatts compare` lets two conversions speak the 30 test sentences in both voices, from the same noise, against fp32:

| | 8 bits | 4 bits, plain rounding | 4 bits, fitted | 8 bits text, 4 bits rest, fitted | **3 bits, fitted** |
|---|---|---|---|---|---|
| Size | 42.2 MB | 24.9 MB | 24.9 MB | 30.2 MB | **20.0 MB** |
| Phonemes of exactly the same length | 97.1 % | 76.3 % | 92.1 % | 97.1 % | **85.6 %** |
| Mean change of a sentence's length | 0.5 % | 3.6 % | 0.7 % | 0.5 % | **1.0 %** |
| Pitch, RMS error | 0.01 semitones | 0.09 | 0.04 | 0.01 | **0.08** |
| Log-mel spectrum of the sound, RMS error | 0.18 dB | 1.21 dB | 0.50 dB | 0.47 dB | **0.91 dB** |

These are distances between numbers, not a judgement by ears or a speech recogniser. Neither was done for 8 and 4 bits. For 3, one Malay
listener compared one text of 15 s in a woman's voice, with 4 bits, 3 bits in the text part and 3 bits throughout, without being told which was
which, and heard no difference. English and the man's voice were not compared.

## Why not 5 to 15 MB

At 3 bits the 40.4 M parameters need about 15 MB before scales. Smaller needs fewer parameters:

- *Packing without loss*: gzip takes 4 % off the file (20.0 to 19.2 MB); the numbers in it are close to random. The web page
  downloads the packed file.
- *2 bits*: not tried. The errors above grow quickly as bits go.
- *Pruning*: the networks are dense matrices. Removing single weights saves no space in this format; removing channels needs retraining.
- *Distillation* into a network of 8 to 15 M parameters is the real way. The recordings behind the voices are private, so the teacher would have
  to speak the training data. That is feasible and permitted by the licence, but needs a GPU for days and listening tests to see what was lost.

A realistic target today is the 20 MB reached, which is within the 10 to 30 MB asked for a bilingual model.
