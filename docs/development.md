# Development

```sh
cargo test                                                                     # without the large files
NUSATTS_MODEL=$PWD/models/nusatts.ntts cargo test -p nusatts-server            # the HTTP API with the real model
```

## Against the original

Only these steps use Python, and only on a developer's machine. They need the repository Scicom-intl/Tiny-TTS of Hugging Face in `T`, PyTorch and
espeak-ng.

```sh
target/release/nusatts convert --input T/xl/pytorch --precision f32 --styles all -o f32.ntts
python tools/export_goldens.py T gold
NUSATTS_MODEL=$PWD/f32.ntts NUSATTS_GOLD=$PWD/gold cargo test --release -p nusatts-inference
```

| Tool | Makes |
|---|---|
| `tools/export_goldens.py` | the original's numbers at every stage, for the parity test |
| `tools/make_phoneme_fixture.py` | `crates/nusatts-phonemizer/tests/lines.tsv` |
| `tools/build_en_lexicon.py`, `tools/export_ms_lists.py` | the word tables |
| `tools/load_http.py` | load on a running server |
| `crates/nusatts-server/examples/duplex_load.rs` (Rust) | the same over full duplex |

## Our own readings

`crates/nusatts-phonemizer/data/ms-own.txt` corrects the reference, for Malay lines only. Every other word is read exactly as in the original.

- The reference takes many Malay words for English and reads them in American English: hospital, foto, drama, normal, para, Muhammad, Islam, ustaz.
  Here they are read as Malay, unless an English word stands next to them (final exam).
- Some words had the wrong e: teori, tenis, kamera, sepak, restoran, ejen.
- Short forms of chats: nk, xde, bnyk, mmg.

Checked by letting a speech recogniser write down five sentences before and after, in both voices, same variation number. Before: "Mahemed dan
Hasin ... dengan Asters Erab", "Pera pelajar". After: as written. It cannot tell a wrong e, and nobody has rated the change by ear.

To add a word: a line with the word, a tab and its phonemes, in the alphabet that `nusatts phonemize` prints.

## Precision

```sh
nusatts convert --input T/xl/pytorch --precision f32 -o f32.ntts
nusatts convert --input T/xl/pytorch --text q8 --decoder q4 --vocoder q4 -o mixed.ntts
nusatts compare --model mixed.ntts --against f32.ntts
```

Conversion gives the same file, byte for byte, for the same input on the same machine.

## What is missing

Listening tests by Malaysians, an automatic score (word error rate by a speech recogniser, a predicted opinion score), and runs on ARM64
hardware.
