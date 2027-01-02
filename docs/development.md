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

Two things were added. Short forms of chats (`data/ms-chat.txt`: nk, xde, bnyk, mmg) change the words, not how a word is read.

`data/en-modern.txt` holds some 360 English words that the reference takes for Malay and reads as they are spelt (livestream as
li-ve-stre-am, aeroplane as a-e-ro-pla-ne, bitcoin as bit-choin, selfie, haircut) or that no table has. They get the readings of espeak-ng's American voice, the
source of all other English words here. Butterworth is written by hand. And a sentence of a Malay text that is all English is spoken with the model's Malaysian English setting. The
same listener compared one mixed and one English text, before and after, and preferred the result of both changes. Connected English (weak forms
of a, to, my, can) was offered too and not picked; the voice was not trained on it.

Four things differ for Malay words, where the reference departs from the dictionary:

- `data/ms-read.txt` has each e of some 220 words (e taling or e pepet: mémang, téori, but dənda, filəm), and whole readings of a few names
  (Penang as pi-néng, as a Malaysian listener said it and chose by ear). 108 doubtful words were looked up in the dictionaries of Dewan Bahasa dan
  Pustaka (https://prpm.dbp.gov.my): of those, the reference reads 21 as they have it, and this crate 107; the words were picked because they were in doubt,
  so this is no measure of Malay at large. The others, loans above all, follow the same pattern or the English Wiktionary
  (https://kaikki.org/dictionary/Malay/), and were not looked up one by one. Where the two disagree (jenis), Dewan Bahasa wins.
- ai and au stay whole before an ending: wa-lau-pun, sam-pai-kan, pu-lau-nya, not wa-la-u-pun.
- kl and kr begin a syllable in loans, where the reference has a glottal stop: nu-klear, de-klarasi, but mak-lum, ik-rar.
- The last e of -er and -syen is weak: komputər, fesyən; leher and karier keep theirs.

They change how a word is read, not the voice model, which was trained with the readings of the reference.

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
