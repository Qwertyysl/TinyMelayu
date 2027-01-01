"""Development-only (Python): lines of Malay, Malaysian English and mixed text with the reference phonemizer's reading of each, for
crates/nusatts-phonemizer/tests/reference.rs. Lines are made from word lists and templates with a fixed seed.

    python tools/make_phoneme_fixture.py <Tiny-TTS checkout> <out.tsv> [lines=3000] [seed=1]
"""
import json
import os
import random
import re
import sys
from multiprocessing import Pool

R, OUT = sys.argv[1], sys.argv[2]
N, SEED = (int(x) for x in (sys.argv[3:] + ["3000", "1"][len(sys.argv) - 3:]))
sys.path.insert(0, R)
os.environ.update(TINYTTS_LEX=f"{R}/lexicon", TINYTTS_MS_CORPUS="2")
from tinytts import g2p_ms as g  # noqa: E402

rnd = random.Random(SEED)
ms = sorted(g.MALAY | g.TALING | g.TALING_MORE | g.ROOT_E | g.PLACES_MS | g.SINGLISH | g.corpus_malay() | set(g.READ) | set(g.E_MORE) | set(g.FIXED) | set(g.SHORT) | set(g.MONTHS_MS))
com, rare = sorted(g.english_common()), sorted(g.english_words() | g.english_more())
com = [w for w in com if re.fullmatch("[a-z']+", w)]
rare = [w for w in rare if re.fullmatch("[a-z'-]+", w)]
ON, NU, CO = ["", "b", "k", "s", "t", "ng", "ny", "sy", "kh", "gh", "j", "c", "d", "g", "l", "m", "n", "p", "r", "h", "y", "w", "kl", "pr", "tr"], "aaaeeiiou", ["", "", "", "n", "ng", "k", "h", "r", "s", "t", "m", "l", "p"]


def nonce():
    return "".join(rnd.choice(ON) + rnd.choice(NU) + rnd.choice(CO) for _ in range(rnd.choice((1, 2, 2, 3)))) + rnd.choice(["", "", "ai", "au"])


def word(mal):
    x = rnd.random()
    w = rnd.choice(ms) if x < mal else rnd.choice(com) if x < 0.9 else rnd.choice(rare) if x < 0.94 else nonce()
    y = rnd.random()
    if y < 0.12:
        w = rnd.choice(["", *g.PREFIXES]) + w + rnd.choice(["", *g.SUFFIXES])
    elif y < 0.15:
        w = f"{rnd.choice(list(g.PRE_READ))}-{w}" + rnd.choice(["", "-kan", "-nya"])
    elif y < 0.17:
        w = w + "-" + w
    elif y < 0.19 and w.isalpha():
        w = w + "2"
    elif y < 0.27:
        w = w.capitalize()
    elif y < 0.28:
        w = w.upper()
    elif y < 0.30:
        w = rnd.choice(sorted(g.INITIALS))
    elif y < 0.305:
        w = rnd.choice("ABCWXI")
    return w


def number():
    n = rnd.randrange(10 ** rnd.randint(1, 7))
    return rnd.choice([f"RM{n:,}", f"RM {n % 900 + 1}.{rnd.randrange(1, 100):02d}", f"RM{n % 90 + 1}k", f"RM{n % 9 + 1}.{rnd.randrange(10)} juta", f"{n % 100}%", f"{n % 50}.{n % 9 + 1}%", str(n), f"{n:,}",
                       f"{rnd.randint(1, 12)}:{rnd.randrange(60):02d}", f"{rnd.randint(1, 12)}.{rnd.choice((15, 30, 45))} pagi", f"pukul {rnd.randint(1, 12)}.30 pm", f"ke-{n % 120 + 1}", f"{n % 31 + 1}th", "1st", "22nd",
                       f"01{rnd.randrange(10)}-{rnd.randrange(1000, 9999)} {rnd.randrange(1000, 9999)}", f"1300 88 {rnd.randrange(1000, 9999)}", f"+6012-345{rnd.randrange(1000, 9999)}", str(rnd.randint(1950, 2040)), f"nombor {rnd.randrange(1000, 9999)}",
                       f"{n % 100}.{rnd.randrange(1000)}", f"{n % 100}k", "007", "3.14", f"{rnd.randint(1, 28)}/{rnd.randint(1, 12)}"])


def line(i):
    lang = ("ms", "en-my")[i % 2]
    mal = rnd.choice((0.8, 0.8, 0.5) if lang == "ms" else (0.1, 0.4, 0.5))
    out = []
    for _ in range(rnd.randint(1, 11)):
        out.append(number() if rnd.random() < 0.07 else word(mal))
        if rnd.random() < 0.12:
            out[-1] += rnd.choice([",", ".", "!", "?", ";", ":", "...", " -", ")"])
    return lang, " ".join(out) + rnd.choice([".", "?", "!", ""])


def read(x):
    from tinytts.text import phonemize_batch
    try:
        return phonemize_batch([x[1]], x[0])[0]
    except Exception:  # noqa: BLE001 - a line the reference itself cannot read
        return None


if __name__ == "__main__":
    sym = set(json.load(open(f"{R}/xl/pytorch/meta.json"))["symbols"])
    lines = [line(i) for i in range(N)]
    real = [tuple(x.rstrip("\n").split("\t")[:2]) for x in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_sentences.tsv"))]
    lines = [(a, b) for a, b in real if a in ("ms", "en-my")] + lines
    with Pool(4) as p:
        got = p.map(read, lines, chunksize=100)
    with open(OUT, "w") as f:
        for (a, b), x in zip(lines, got):
            if x is not None:
                f.write(f"{a}\t{b}\t{''.join(c for c in x if c in sym)}\n")
    print(sum(x is not None for x in got), "lines,", sum(x is None for x in got), "the reference could not read")
