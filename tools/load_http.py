"""Development-only (Python, standard library): what clients of a running server see.

    python tools/load_http.py http://127.0.0.1:8080 [clients ...]
"""
import concurrent.futures as cf
import json
import os
import statistics as st
import sys
import time
import urllib.error
import urllib.request

base, levels = sys.argv[1], [int(x) for x in sys.argv[2:]] or [1, 2, 4, 8]
here = os.path.dirname(os.path.abspath(__file__))
lines = [l.rstrip("\n").split("\t") for l in open(os.path.join(here, "eval_sentences.tsv"), encoding="utf-8")]


def one(l):
    body = json.dumps({"input": l[1], "language": l[0], "voice": "malay_female", "format": "pcm"}).encode()
    q = urllib.request.Request(base + "/v1/audio/speech/stream", body, {"content-type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(q) as r:
            n = len(r.read(1))
            first = time.perf_counter() - t
            n += len(r.read())
    except urllib.error.HTTPError as e:
        return e.code, 0, 0, 0
    return 200, first, time.perf_counter() - t, n / 48000


print("clients  requests  refused  first audio ms: median  worst   whole ms: median  worst   audio seconds per second")
for c in levels:
    jobs = lines * (2 if c < 4 else 4)
    t = time.perf_counter()
    with cf.ThreadPoolExecutor(c) as pool:
        r = list(pool.map(one, jobs))
    wall = time.perf_counter() - t
    ok = [x for x in r if x[0] == 200]
    f, w = [1000 * x[1] for x in ok], [1000 * x[2] for x in ok]
    print(f"{c:7} {len(r):9} {len(r) - len(ok):8} {st.median(f):23.0f} {max(f):6.0f} {st.median(w):18.0f} {max(w):6.0f} {sum(x[3] for x in ok) / wall:26.1f}")
