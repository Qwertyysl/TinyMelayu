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

## Do not correct the readings

The reference reads many words of Malay lines in American English: hospital, foto, drama, Muhammad, ustaz. Reading about 120 of them as they are
spelt was tried on 1 January 2027. A speech recogniser then wrote down more words correctly, but the one Malay listener who was asked found the
original more natural, so it was taken out. The voice learnt from recordings of people with exactly these symbols next to them: the symbols are names
for what those people said, not a description of it. Change them only if Malay listeners prefer the result.

The same listener was asked about the language model's wording: its plainer, more formal Malay sounded better in this voice than instructions to write
colloquially (kau, tak, nak throughout), so the formal instructions in `site/app.js` stay.

Only short forms of chats were added (`data/ms-chat.txt`): nk, xde, bnyk, mmg. They change the words, not how a word is read.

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
