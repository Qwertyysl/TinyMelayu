"""Development-only (Python/PyTorch): runs the published Tiny-TTS reference and writes every intermediate tensor to an .ntts
container, so that the Rust engine can be checked stage by stage. Not part of the runtime.

    python tools/export_goldens.py <Tiny-TTS checkout> <out dir>
"""
import json
import os
import struct
import sys

import numpy as np

R, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, R)
import torch  # noqa: E402

from tinytts.model import harmonic_source  # noqa: E402
from tinytts.synth import Synth  # noqa: E402

CASES = [
    ("ms_female", "ms", "malay_female", None, "Aku rasa benda ni memang menarik."),
    ("mix_male", "en-my", "malay_male", None, "Actually, aku rasa kita boleh buat benda ni dengan lebih baik."),
    ("ms_female_angry", "ms", "malay_female", "angry", "Kenapa kau tak bagitahu aku awal-awal?"),
    ("ms_male_chuckle", "ms", "malay_male", "chuckling softly, amused", "Eh, betul ke? Aku tak tahu pun!"),
]


def write(path, tensors, meta):
    head, blob = {}, b""
    for k, v in tensors.items():
        v = np.ascontiguousarray(v.detach().cpu().numpy() if torch.is_tensor(v) else v).astype("<f4")
        blob += b"\0" * (-len(blob) % 64)
        head[k] = {"dtype": "f32", "shape": list(v.shape), "offset": len(blob), "size": v.nbytes}
        blob += v.tobytes()
    h = json.dumps({"meta": meta, "tensors": head}, ensure_ascii=False).encode()
    h += b" " * (-(16 + len(h)) % 64)
    with open(path, "wb") as f:
        f.write(b"NTTS" + struct.pack("<IQ", 1, len(h)) + h + blob)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    os.makedirs(OUT, exist_ok=True)
    s = Synth(f"{R}/xl/pytorch/am.pt", f"{R}/xl/pytorch/voc.pt", f"{R}/xl/pytorch/meta.json", "cpu")
    am, voc = s.am, s.voc
    for name, lang, voice, style, text in CASES:
        (_, part, _, hush), = s._parts(text, voice, lang, False, False, 0.0, style)
        ph, spk, lg, st = s._inputs(part, voice, lang, style, 7, True, 1.0, hush)
        guide = s.guided(style, 1.0, voice)
        noise = torch.randn(1, ph.shape[1], 3)
        mask = (ph > 0).float()[..., None]
        c = am.utterance(spk, lg, st)
        h = am.encoder(ph, c, mask)
        plain, g = None, guide
        if guide != 1:
            c0 = am.utterance(spk, lg, torch.zeros_like(st))
            plain = am.encoder(ph, c0, mask), c0
            b = ph == am.burst
            g = torch.where(b | torch.cat((torch.zeros_like(b[:, :1]), b[:, :-1]), 1), 1.0, guide)[..., None]
        p = am.prosody.sample(h, c, mask, noise, 4, 0.667, plain, g)
        x, c_, fmask, pos, feat, f0, dur = am.frames(ph, spk, lg, st, noise=noise, steps=4, temperature=0.667, guide=guide, return_dur=True)
        mel = (am.decoder(x, c_, fmask, pos, feat, None) * am.cfg.mel_std + am.cfg.mel_mean)
        src = harmonic_source(f0, voc.frame_hop, voc.sr)
        wav = voc(mel.transpose(1, 2), f0)
        write(f"{OUT}/{name}.ntts", dict(ph=ph[0].float(), c=c[0], h=h[0], noise=noise[0], p=p[0], dur=dur[0], feat=feat[0], f0=f0[0], mel=mel[0], src=src[0], wav=wav[0]),
              dict(text=text, lang=lang, voice=voice, style=style, guide=guide, marked=part))
        print(name, ph.shape, mel.shape, wav.shape)


main()
