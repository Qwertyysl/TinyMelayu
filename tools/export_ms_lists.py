"""Development-only (Python): writes the word lists of the reference's Malaysian phonemizer (tinytts/g2p_ms.py and lexicon/ms-corpus*) to
crates/nusatts-phonemizer/data/ms-lists.txt: "@NAME", then a word a line, with a tab and its value where the list is a table.

    python tools/export_ms_lists.py <Tiny-TTS checkout> <out file>
"""
import sys

R, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, R)
from tinytts import g2p_ms as g  # noqa: E402

lists = {n: getattr(g, n) for n in ("MALAY", "SCHWA_FIX", "TALING", "TALING_MORE", "MONTHS_MS", "PLACES_MS", "MS_LINE", "NOT_MALAY", "SINGLISH", "E_PATTERN", "E_MORE", "FIXED", "READ",
                                   "SHORT", "ROOT_E", "STEMS", "INITIALS", "NOT_INITIALS", "LOOKS_MALAY", "PRE_READ", "SUF_READ", "LOST", "LETTERS")}
lists["CORPUS"] = {w.strip() for w in open(f"{R}/lexicon/ms-corpus.txt") if w.strip()}
lists["SURE"] = dict(line.split()[:2] for line in open(f"{R}/lexicon/ms-corpus2.tsv") if line.strip())
with open(OUT, "w") as f:
    for n, x in lists.items():
        f.write(f"@{n}\n" + "".join(f"{k}\t{x[k]}\n" if isinstance(x, dict) else f"{k}\n" for k in sorted(x)))
