"""Development-only evaluation (Python; not part of the runtime). For each directory of NN*.wav files, prints a Whisper
word/character error rate and a PREDICTED MOS (UTMOS22). Both are automatic proxies, not listening tests.

    python tools/eval_audio.py <whisper model> dir [dir ...]      # NN is the 1-based line of eval_sentences.tsv
"""
import glob
import os
import re
import sys

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = [line.rstrip("\n").split("\t") for line in open(os.path.join(HERE, "eval_sentences.tsv"), encoding="utf-8")]
SAME = {"okey": "okay", "ok": "okay", "ni": "ini", "tu": "itu", "dah": "sudah", "udah": "sudah", "nak": "hendak", "tak": "tidak", "enggak": "tidak", "kalo": "kalau", "mak cik": "makcik", "5": "five", "1": "satu", "9": "sembilan", "200": "dua ratus"}


def norm(s):
    s = re.sub(r"[^a-z0-9' ]", " ", s.lower().replace("-", " "))
    s = re.sub(r"\s+", " ", s).strip().replace("mak cik", "makcik")
    return " ".join(SAME.get(w, w) for w in s.split())


def main():
    asr = WhisperModel(sys.argv[1], device="cpu", compute_type="int8", cpu_threads=4)
    utmos = None
    if os.environ.get("UTMOS_DIR"):
        sys.path.insert(0, os.environ["UTMOS_DIR"])
        import utmos_loader
        utmos = utmos_loader.load(os.environ["UTMOS_DIR"])
    for d in sys.argv[2:]:
        ref, hyp, mos, lang = [], [], [], []
        for f in sorted(glob.glob(os.path.join(d, "*.wav"))):
            i = int(re.match(r"\d+", os.path.basename(f))[0]) - 1
            w, sr = sf.read(f, dtype="float32")
            w = librosa.resample(w, orig_sr=sr, target_sr=16000)
            seg, _ = asr.transcribe(w, language="ms" if ROWS[i][0] == "ms" else None, beam_size=1, condition_on_previous_text=False)
            t = "".join(s.text for s in seg)
            ref.append(norm(ROWS[i][1])); hyp.append(norm(t)); lang.append(ROWS[i][0])
            if os.environ.get("VERBOSE"):
                print(f"   {os.path.basename(f)}: {t}")
            if utmos:
                with torch.no_grad():
                    mos.append(float(utmos(w)))
        pick = lambda a, g: [x for x, y in zip(a, lang) if y == g]  # noqa: E731
        cer = " ".join(f"{g}:{100 * jiwer.cer(pick(ref, g), pick(hyp, g)):.1f}" for g in sorted(set(lang)))
        print(f"{d}: n={len(ref)} WER {100 * jiwer.wer(ref, hyp):.1f}% CER {100 * jiwer.cer(ref, hyp):.1f}% ({cer})" + (f" UTMOS {np.mean(mos):.3f} sd {np.std(mos):.2f}" if mos else ""), flush=True)


main()
