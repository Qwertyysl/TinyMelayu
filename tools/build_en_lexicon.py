"""Development-only (Python): builds crates/nusatts-phonemizer/data/en.lex, the English word -> IPA table that replaces espeak-ng at run time.
The reference phonemizer reads every English word of a Malay or Manglish line on its own, so a table of single-word readings gives exactly
what the acoustic model was trained on. Words the table lacks are read by learned letter-to-sound rules (en.lts).

    python tools/build_en_lexicon.py <Tiny-TTS checkout> <out dir>
"""
import collections
import json
import os
import re
import sys
from multiprocessing import Pool

R, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, R)


def read(words):
    from tinytts.text import phonemize_batch
    return phonemize_batch(words, "en")


def align(pairs, rounds=6):
    """Each letter -> 0 to 3 phones, by Viterbi EM."""
    p = collections.defaultdict(float)
    for w, ph in pairs:
        for c in w:
            for x in ph:
                p[c, (x,)] += 1.0 / len(ph)
    tot = collections.Counter()
    for (c, x), v in list(p.items()):
        tot[c] += v
    p = {k: v / tot[k[0]] * 0.5 for k, v in p.items()}
    for r in range(rounds):
        cnt, out = collections.Counter(), []
        for w, ph in pairs:
            n, m = len(w), len(ph)
            best = [[-1e9] * (m + 1) for _ in range(n + 1)]
            back = [[0] * (m + 1) for _ in range(n + 1)]
            best[0][0] = 0.0
            for i in range(n):
                for j in range(m + 1):
                    if best[i][j] < -1e8:
                        continue
                    for k in range(0, 5):
                        if j + k > m:
                            break
                        x = tuple(ph[j:j + k])
                        q = LOG.get((w[i], x), None) if r else None
                        if q is None:
                            q = -4.0 - 2.5 * k if k != 1 else __import__("math").log(p.get((w[i], x), 1e-5) + 1e-6)
                        s = best[i][j] + q
                        if s > best[i + 1][j + k]:
                            best[i + 1][j + k], back[i + 1][j + k] = s, k
            j, seg = m, []
            for i in range(n, 0, -1):
                k = back[i][j]
                seg.append(tuple(ph[j - k:j]))
                j -= k
            seg = seg[::-1]
            if best[n][m] > -1e8:
                out.append((w, seg))
                cnt.update(zip(w, seg))
        import math
        t = collections.Counter()
        for (c, x), v in cnt.items():
            t[c] += v
        LOG.clear()
        LOG.update({k: math.log(v / t[k[0]]) for k, v in cnt.items()})
    return out


LOG = {}
# context windows (letters to the left, letters to the right), from the narrowest to the widest
WIN = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4), (4, 4)]


def rules(aligned):
    """Decision list with back-off: a wider context is kept only where it says something else than the narrower one it falls back to."""
    tab = [collections.defaultdict(collections.Counter) for _ in WIN]
    for w, seg in aligned:
        s = "#" * 4 + w + "#" * 4
        for i, x in enumerate(seg):
            for t, (a, b) in zip(tab, WIN):
                t[s[4 + i - a:5 + i + b]][x] += 1
    keep = [dict() for _ in WIN]
    for k, (a, b) in enumerate(WIN):
        for ctx, cnt in tab[k].items():
            x, n = cnt.most_common(1)[0]
            if k and n < 2:
                continue
            prev = None
            for q in range(k - 1, -1, -1):
                pa, pb = WIN[q]
                sub = ctx[a - pa:a + 1 + pb]
                if sub in keep[q]:
                    prev = keep[q][sub]
                    break
            if prev != x:
                keep[k][ctx] = x
    return keep


def apply(keep, w):
    s, out = "#" * 4 + w + "#" * 4, ""
    for i in range(len(w)):
        for k in range(len(WIN) - 1, -1, -1):
            a, b = WIN[k]
            x = keep[k].get(s[4 + i - a:5 + i + b])
            if x is not None:
                out += "".join(x)
                break
    return out


def vint(n):
    b = bytearray()
    while True:
        b.append(n & 127 | (128 if n > 127 else 0))
        n >>= 7
        if not n:
            return bytes(b)


def main():
    lex = os.path.join(R, "lexicon")
    common = {w.strip().lower() for w in open(f"{lex}/en-common.txt")}
    more = {w.strip() for w in open(f"{lex}/en-more.txt")}
    cmu = {ln.split(" ", 1)[0].split("(")[0].lower() for ln in open(f"{lex}/cmudict.dict", encoding="utf-8", errors="ignore")}
    sys.path.insert(0, R)
    from tinytts import g2p_ms as g
    extra = {"u-turn", "check-in"} | g.NOT_MALAY | g.STEMS | g.LOOKS_MALAY
    words = sorted(w for w in common | more | cmu | extra if w and w.isascii())
    sym = set(json.load(open(f"{R}/xl/pytorch/meta.json"))["symbols"])
    with Pool(4) as pool:
        got = [x for part in pool.map(read, [words[i:i + 2000] for i in range(0, len(words), 2000)], chunksize=4) for x in part]
    ipa = {w: "".join(c for c in x if c in sym) for w, x in zip(words, got)}  # symbols the model does not have are dropped by encode() anyway
    alpha = sorted({c for x in ipa.values() for c in x})
    code = {c: i for i, c in enumerate(alpha)}
    print(len(words), "words", len(alpha), "phone symbols")
    # front-coded blocks of 16: [shared][rest len][rest][flags][ipa len][ipa]
    blob, index = bytearray(), []
    prev = ""
    for i, w in enumerate(words):
        if i % 16 == 0:
            index.append(len(blob))
            prev = ""
        k = len(os.path.commonprefix([prev, w]))
        x = ipa[w]
        blob += bytes([k, len(w) - k]) + w[k:].encode() + bytes([(w in common) | (w in more) << 1 | (w in cmu) << 2, len(x)]) + bytes(code[c] for c in x)
        prev = w
    os.makedirs(OUT, exist_ok=True)
    a = "".join(alpha).encode()
    with open(f"{OUT}/en.lex", "wb") as f:
        f.write(b"ELEX" + len(words).to_bytes(4, "little") + len(a).to_bytes(4, "little") + a + len(index).to_bytes(4, "little") + b"".join(i.to_bytes(4, "little") for i in index) + blob)
    # letter-to-sound rules, learned on words of letters only; every 20th word is held out to measure them
    pairs = [(w, ipa[w]) for w in words if re.fullmatch(r"[a-z']{2,}", w) and ipa[w] and " " not in ipa[w]]
    train = [p for i, p in enumerate(pairs) if i % 20]
    held = [p for i, p in enumerate(pairs) if i % 20 == 0]
    with Pool(1) as _:
        pass
    import random
    random.Random(0).shuffle(train)
    al = align(train)
    keep = rules(al)
    import difflib  # noqa: F401
    ok = sum(apply(keep, w) == x for w, x in held)
    strip = lambda s: s.replace("ˈ", "").replace("ˌ", "")  # noqa: E731
    ok2 = sum(strip(apply(keep, w)) == strip(x) for w, x in held)
    hc = [(w, x) for w, x in held if w in common]
    print("rules", sum(map(len, keep)), f"held-out exact {100 * ok / len(held):.1f}% (without stress {100 * ok2 / len(held):.1f}%), common words {100 * sum(apply(keep, w) == x for w, x in hc) / max(1, len(hc)):.1f}%")
    with open(f"{OUT}/en.lts", "wb") as f:
        f.write(b"ELTS" + bytes([len(WIN)]))
        for (l, r), d in zip(WIN, keep):
            f.write(bytes([l, r]) + len(d).to_bytes(4, "little"))
            for ctx, x in sorted(d.items()):
                f.write(ctx.encode() + bytes([len(x)]) + bytes(code[c] for c in x))
    print({n: os.path.getsize(f"{OUT}/{n}") for n in ("en.lex", "en.lts")})


if __name__ == "__main__":
    main()
