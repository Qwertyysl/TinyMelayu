#!/usr/bin/env python3
"""Choose the word pieces that scripts/trim-gemma.py keeps.

  python3 scripts/pick-pieces.py IN.gguf tokenizer.json OUT.keep 20:posts.txt 80:wiki.txt 1:must.txt ...

IN.gguf and tokenizer.json are those of the same Gemma 4. Each text file comes with the number of times that a piece must occur in it to
stay. Only pieces in Latin letters, digits and common signs are taken. Needs the package tokenizers (0.21).
"""
import collections
import importlib.util
import os
import re
import sys

from tokenizers import Tokenizer

spec = importlib.util.spec_from_file_location("trim", os.path.join(os.path.dirname(os.path.abspath(__file__)), "trim-gemma.py"))
trim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trim)

FINE = re.compile("[\n\t\u2581 -~\u00a0-\u00ff\u2010-\u2027\u2030-\u203a\u20ac]+")


def main(model, tokenizer, target, *texts):
    with open(model, "rb") as f:
        meta = trim.read(f)[1]
    pieces = [t.decode("utf8", "replace") for t in meta["tokenizer.ggml.tokens"][1][1]]
    number = {t: i for i, t in enumerate(pieces)}
    rank = {}
    for r, m in enumerate(meta["tokenizer.ggml.merges"][1][1]):
        rank.setdefault(tuple(m.decode().split(" ")), r)
    fine = [bool(FINE.fullmatch(t)) for t in pieces]
    cut = Tokenizer.from_file(tokenizer)

    keep = {i for i, t in enumerate(pieces) if len(t) == 1 and fine[i]} | {number[t] for t in ("\n\n", "\n\n\n")}
    for spec in texts:
        least, name = spec.split(":", 1)
        seen = collections.Counter()
        with open(name, encoding="utf8", errors="ignore") as f:
            while lines := f.readlines(4_000_000):
                for e in cut.encode_batch([x.rstrip("\n") for x in lines], add_special_tokens=False):
                    seen.update(e.ids)
        keep |= {i for i, n in seen.items() if n >= int(least) and fine[i]}

    # every piece that a kept one is put together from, or it could never be reached
    todo = list(keep)
    while todo:
        parts = list(pieces[todo.pop()])
        while len(parts) > 1:
            r, j = min((rank.get((parts[j], parts[j + 1]), 1 << 30), j) for j in range(len(parts) - 1))
            if r == 1 << 30:
                break
            parts[j:j + 2] = [parts[j] + parts[j + 1]]
            keep.add(number[parts[j]])
    bits = bytearray(len(pieces) // 8)
    for i in keep:
        bits[i >> 3] |= 1 << (i & 7)
    with open(target, "wb") as f:
        f.write(bits)
    print(f"{len(keep)} of {len(pieces)} pieces")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
