# Compression

| Step | Size | What changes |
|---|---|---|
| Original, fp32 | 203 MB on disk (acoustic model and vocoder) | reference |
| Training-only layers dropped, conditions computed beforehand, two voices | 161.6 MB | rounding only |
| 8-bit weights | 42.2 MB | see below |
| **4-bit weights, fitted** (default) | **24.9 MB** | see below |

**Conditions computed beforehand.** The layers that turn voice, language, style and time step into scales and shifts hold 9 million parameters
and only ever see a few inputs. Their outputs are stored instead.

**Weights.** 8 bits: a scale for each output. 4 bits: a scale for 32 weights, and the weights are rounded one input after another so that the next
ones make good the error (GPTQ), on the inputs seen while the full model speaks the 48 sentences in `crates/nusatts-convert/data`. None of these
is a test sentence. Norms, biases and tiny layers stay in fp32, the last layer of decoder and vocoder in 8 bits.

## What it costs

`nusatts compare` lets two conversions speak the 30 test sentences in both voices, from the same noise, against fp32:

| | 8 bits | 4 bits, plain rounding | **4 bits, fitted** | 8 bits text, 4 bits rest, fitted |
|---|---|---|---|---|
| Size | 42.2 MB | 24.9 MB | **24.9 MB** | 30.2 MB |
| Phonemes of exactly the same length | 97.1 % | 76.3 % | **92.1 %** | 97.1 % |
| Mean change of a sentence's length | 0.5 % | 3.6 % | **0.7 %** | 0.5 % |
| Pitch, RMS error | 0.01 semitones | 0.09 | **0.04** | 0.01 |
| Log-mel spectrum of the sound, RMS error | 0.18 dB | 1.21 dB | **0.50 dB** | 0.47 dB |

These are distances between numbers, not a judgement by ears or a speech recogniser. Neither was done.

## Why not 5 to 15 MB

At 4 bits the 40.4 M parameters need about 20 MB before scales. Smaller needs fewer parameters:

- *Packing without loss*: gzip takes 7 % off the 4-bit file (24.9 to 23.2 MB) and xz 8 %; the numbers in it are close to random. The web page
  downloads the packed file.
- *3 bits*, fitted like the 4, tried on 1 January 2027 and not adopted until someone has listened. Packed sizes: 21.9 MB with the text part at
  3 bits, 20.2 MB with the decoder too, 19.1 MB with everything. The sound's error against fp32 grows from 0.50 dB to 0.56, 0.83 and 0.91 dB.
  The target would still be missed.
- *Pruning*: the networks are dense matrices. Removing single weights saves no space in this format; removing channels needs retraining.
- *Distillation* into a network of 8 to 15 M parameters is the real way. The recordings behind the voices are private, so the teacher would have
  to speak the training data. That is feasible and permitted by the licence, but needs a GPU for days and listening tests to see what was lost.

A realistic target today is the 25 MB reached, which is within the 10 to 30 MB asked for a bilingual model.
