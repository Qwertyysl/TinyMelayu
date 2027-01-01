#!/usr/bin/env python3
"""Cut a Gemma 4 GGUF down to the words of Malay and English.

  python3 -I scripts/trim-gemma.py IN.gguf KEEP OUT.gguf

Two thirds of Gemma 4 E2B is two tables with one row for each of 262,144 word
pieces in about 140 languages. KEEP says which pieces stay: one bit each, in
the order of the model. Their rows are copied byte for byte and nothing else
in the network changes, so an answer that uses only kept pieces stays the same.

Python's own library only. The method is the one published with
huggingface.co/mk141121/be-robot-gemma4-e2b-vien-gguf (Vietnamese + English).
"""
import os
import struct
import sys

PLAIN = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9
TABLES = {"token_embd.weight", "per_layer_token_embd.weight"}
TOKENS = "tokenizer.ggml."


def read(f):
    """The header: version, metadata {key: (type, value)}, tensors, offset of the data."""
    if f.read(4) != b"GGUF":
        sys.exit("not a GGUF file")
    version, tensors, keys = struct.unpack("<IQQ", f.read(20))

    def text():
        return f.read(struct.unpack("<Q", f.read(8))[0])

    def value(kind):
        if kind == STRING:
            return text()
        if kind == ARRAY:
            item, count = struct.unpack("<IQ", f.read(12))
            if item == STRING:
                return item, [text() for _ in range(count)]
            form = f"<{count}{PLAIN[item]}"
            return item, list(struct.unpack(form, f.read(struct.calcsize(form))))
        form = "<" + PLAIN[kind]
        return struct.unpack(form, f.read(struct.calcsize(form)))[0]

    meta = {}
    for _ in range(keys):
        key = text().decode()
        kind = struct.unpack("<I", f.read(4))[0]
        meta[key] = kind, value(kind)
    listing = []
    for _ in range(tensors):
        name = text().decode()
        dims = struct.unpack("<I", f.read(4))[0]
        shape = struct.unpack(f"<{dims}Q", f.read(8 * dims))
        kind, offset = struct.unpack("<IQ", f.read(12))
        listing.append((name, shape, kind, offset))
    align = meta.get("general.alignment", (4, 32))[1]
    return version, meta, listing, pad(f.tell(), align), align


def pad(n, align):
    return (n + align - 1) // align * align


def write_header(f, version, meta, listing):
    def text(s):
        f.write(struct.pack("<Q", len(s)) + s)

    f.write(b"GGUF" + struct.pack("<IQQ", version, len(listing), len(meta)))
    for key, (kind, value) in meta.items():
        text(key.encode())
        f.write(struct.pack("<I", kind))
        if kind == STRING:
            text(value)
        elif kind == ARRAY:
            item, values = value
            f.write(struct.pack("<IQ", item, len(values)))
            if item == STRING:
                for v in values:
                    text(v)
            else:
                f.write(struct.pack(f"<{len(values)}{PLAIN[item]}", *values))
        else:
            f.write(struct.pack("<" + PLAIN[kind], value))
    for name, shape, kind, offset in listing:
        text(name.encode())
        f.write(struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, offset))


def main(source, keep, target):
    with open(keep, "rb") as f:
        bits = f.read()
    with open(source, "rb") as f:
        version, meta, listing, data, align = read(f)
        end = os.fstat(f.fileno()).st_size - data
        tokens = meta[TOKENS + "tokens"][1][1]
        count = len(tokens)
        if len(bits) * 8 != count:
            sys.exit(f"the list is for {len(bits) * 8} pieces, the model has {count}")
        # pieces that are not plain text (turn marks, single bytes) always stay
        kinds = meta[TOKENS + "token_type"][1][1]
        kept = [i for i in range(count) if bits[i >> 3] >> (i & 7) & 1 or kinds[i] != 1]
        new = {old: i for i, old in enumerate(kept)}

        for key in ("tokens", "scores", "token_type"):
            kind, (item, values) = meta[TOKENS + key]
            meta[TOKENS + key] = kind, (item, [values[i] for i in kept])
        words = {tokens[i] for i in kept}
        kind, (item, merges) = meta[TOKENS + "merges"]
        pairs = (m.split(b" ") for m in merges)
        meta[TOKENS + "merges"] = kind, (item, [
            a + b" " + b for a, b in pairs if a in words and b in words and a + b in words])
        for key, (kind, value) in meta.items():
            if key.startswith(TOKENS) and key.endswith("_token_id"):
                meta[key] = kind, new[value]
        meta["general.name"] = STRING, b"Gemma 4 E2B, Malay + English words only (NUSATTS)"

        order = sorted(listing, key=lambda t: t[3])
        sizes = {t[0]: (order[i + 1][3] if i + 1 < len(order) else end) - t[3] for i, t in enumerate(order)}
        out, at = [], 0
        for name, shape, kind, offset in order:
            size = sizes[name]
            if name in TABLES:
                row = size // count
                if shape[1] != count or size - row * count >= align:
                    sys.exit(f"{name}: unexpected size")
                shape, size = (shape[0], len(kept)), row * len(kept)
            out.append((name, shape, kind, at))
            at = pad(at + size, align)

        with open(target + ".part", "wb") as o:
            write_header(o, version, meta, out)
            base = pad(o.tell(), align)
            for (name, _, _, start), (_, _, _, offset) in zip(out, order):
                o.write(b"\0" * (base + start - o.tell()))
                if name not in TABLES:
                    f.seek(data + offset)
                    left = sizes[name]
                    while left:
                        left -= o.write(f.read(min(left, 1 << 24)))
                    continue
                row = sizes[name] // count
                first = 0
                while first < len(kept):  # neighbours in one go
                    last = first
                    while last + 1 < len(kept) and kept[last + 1] == kept[last] + 1:
                        last += 1
                    f.seek(data + offset + kept[first] * row)
                    o.write(f.read((last + 1 - first) * row))
                    first = last + 1
            o.write(b"\0" * (pad(o.tell(), align) - o.tell()))
    os.replace(target + ".part", target)
    print(f"{len(kept)} of {count} pieces, {os.path.getsize(target) / 1e6:.0f} MB")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
