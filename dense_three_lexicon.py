"""Write self-contained action GGUFs with only a selected input vocabulary."""

import math
import struct
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import dense_three_action_exit_trial as t
from binding_portable import checksum

SCRIPT = Path(__file__)
a, n, z = t.a, t.n, t.z
pack = z.pack
ROOT = a.ROOT / "lexicon"
BASE, LOW, USED = "original", "prefix", "activated"
ARMS = (BASE, LOW, USED)
N = 131072
K = 4096
SPECIAL = 1000
MANDATORY = 1256
WIDTH = 2816
QROW = 1210
TOKENS = "tokenizer.ggml.tokens"
KINDS = "tokenizer.ggml.token_type"
MERGES = "tokenizer.ggml.merges"


def entry(header, name):
    return pack.unique(header, name) + 8 + len(name)


def read_strings(header, key):
    offset = entry(header, key)
    kind, sub, count = struct.unpack_from("<IIQ", header, offset)
    if (kind, sub) != (9, 8) or not 1 <= count <= 300000:
        raise ValueError("Unexpected token metadata")
    start = offset + 16
    vals = []
    for _ in range(count):
        length = struct.unpack_from("<Q", header, start)[0]
        start += 8
        if not 0 < length <= 1024 or start + length > len(header):
            raise ValueError("Malformed BPE data")
        vals.append(bytes(header[start : start + length]))
        start += length
    return offset, start, vals


def strings(values):
    return struct.pack("<IIQ", 9, 8, len(values)) + b"".join(
        struct.pack("<Q", len(w)) + w for w in values
    )


@cache
def training():
    seen = set()
    for s in (a.TRAIN, *a.DEV):
        a.checked(s)
        ids = n.check_rows(a.marker(s), a.source().STORAGE, 384)[0]
        seen.update(k for row in ids for k in row)
    if not seen or min(seen) < 0 or max(seen) >= N:
        raise ValueError("Wrong training ids")
    return frozenset(seen)


def closure(tokens, initial, merges):
    parents = {}
    for i, j, k in merges:
        if (
            min(i, j, k) < 0
            or max(i, j, k) >= len(tokens)
            or tokens[i] + tokens[j] != tokens[k]
        ):
            raise ValueError("Broken BPE ancestry")
        parents.setdefault(k, set()).update((i, j))
    seen = set(initial)
    current = list(initial)
    while current:
        for x in parents.get(current.pop(), ()):
            if x not in seen:
                current.append(x)
                seen.add(x)
    return seen


def select(tokens, rules, active, arm, limit=K, mandatory=MANDATORY):
    if arm not in ARMS or not 0 < mandatory <= limit <= len(tokens):
        raise ValueError("Unsupported selection")
    if any(i < 0 or i >= len(tokens) for i in active):
        raise ValueError("Out of range token")
    if arm == BASE:
        return tuple(range(len(tokens)))
    chosen = set(range(mandatory))
    if arm == USED:
        chosen.update(closure(tokens, active, rules))
    if len(chosen) > limit:
        raise ValueError("Vocabulary budget too small")
    for i in range(mandatory, len(tokens)):
        if len(chosen) == limit:
            break
        chosen.add(i)
    return tuple(sorted(chosen))


def vocabulary(header, arm):
    start, stop, words = read_strings(header, TOKENS)
    first, last, merges = read_strings(header, MERGES)
    types = entry(header, KINDS)
    end = types + 16 + 4 * N
    if (
        len(words) != N
        or len(merges) != 269443
        or struct.unpack_from("<IIQ", header, types) != (9, 5, N)
        or struct.unpack_from(f"<{N}i", header, types + 16)
        != (3,) * SPECIAL + (1,) * (N - SPECIAL)
        or sum(len(w.decode()) == 1 for w in words[SPECIAL:MANDATORY]) != 256
    ):
        raise ValueError("Incompatible control or byte rows")
    if arm == BASE:
        return [], tuple(range(N))
    mapping = {w: i for i, w in enumerate(words)}
    if len(mapping) != N:
        raise ValueError("Duplicate token strings")
    rules = []
    for rule in merges:
        x, y = rule.split(b" ")
        rules.append((mapping[x], mapping[y], mapping[x + y]))
    rows = select(words, rules, training(), arm)
    keep = set(rows)
    kept = [
        word
        for word, (i, j, k) in zip(merges, rules, strict=True)
        if i in keep and j in keep and k in keep
    ]
    count = entry(header, "mistral3.vocab_size")
    if (
        struct.unpack_from("<II", header, count) != (4, N)
        or not count < start < stop < types < end < first < last
    ):
        raise ValueError("Unexpected vocabulary directory")
    replacements = [
        (count, count + 8, struct.pack("<II", 4, len(rows))),
        (start, stop, strings([words[i] for i in rows])),
        (
            types,
            end,
            struct.pack("<IIQ", 9, 5, len(rows))
            + header[types + 16 : types + 16 + 4 * len(rows)],
        ),
        (first, last, strings(kept)),
    ]
    return replacements, rows


def layout(header, items, depth, arm):
    prefix, chosen = z.layout(header, items, False, depth)
    if (
        chosen[1].name != "token_embd.weight"
        or chosen[1].kind != 11
        or chosen[1].shape != (WIDTH, N, 1, 1)
        or chosen[1].size != QROW * N
    ):
        raise ValueError("Unexpected shared embedding")
    pos = pack.unique(prefix, chosen[0].name)
    meta = bytearray(prefix[:pos])
    replacements, rows = vocabulary(meta, arm)
    for u, v, part in reversed(replacements):
        meta[u:v] = part
    offset = params = 0
    spans = []
    for x in chosen:
        name = x.name.encode()
        nd = pos + 8 + len(name)
        if (
            prefix[pos:nd] != struct.pack("<Q", len(name)) + name
            or struct.unpack_from("<I", prefix, nd)[0] != 4
        ):
            raise ValueError("Corrupt tensor directory")
        end = nd + 4 + 4 * 8 + 12
        record = bytearray(prefix[pos:end])
        struct.pack_into("<Q", record, len(record) - 8, offset)
        pos = end
        if x.name == "token_embd.weight":
            struct.pack_into("<Q", record, 8 + len(name) + 4 + 8, len(rows))
            for left, right in pack.runs(rows):
                spans.append((x.position + left * QROW, (right - left) * QROW))
            offset += QROW * len(rows)
            params += WIDTH * len(rows)
        else:
            spans.append((x.position, x.size))
            offset += x.size
            params += math.prod(x.shape)
        if offset % 32:
            raise ValueError("Unaligned embedding table")
        meta.extend(record)
    if any(prefix[pos:]) or sum(length for _, length in spans) != offset:
        raise ValueError("Incomplete directory")
    meta += bytes(-len(meta) % 32)
    if arm == BASE and meta != prefix:
        raise ValueError("Full control differs from existing cut")
    return bytes(meta), rows, spans, params


def stream(source, oldsize, spans):
    for start, length in spans:
        source.seek(oldsize + start)
        while length:
            part = source.read(min(2**20, length))
            if not part:
                raise ValueError("Incomplete tensor")
            yield part
            length -= len(part)


def write(source, dest, depth, arm):
    with source.open("rb") as inp, dest.open("xb") as out:
        old, items = pack.inspect(inp, False)
        header, rows, spans, params = layout(old, items, depth, arm)
        out.write(header)
        for buf in stream(inp, len(old), spans):
            out.write(buf)
    with source.open("rb") as inp, dest.open("rb") as out:
        if out.read(len(header)) != header:
            raise ValueError("Edited directory changed")
        for buf in stream(inp, len(old), spans):
            if out.read(len(buf)) != buf:
                raise ValueError("Altered weight bytes")
        if out.read(1):
            raise ValueError("Unexpected trailing bytes")
    return (checksum(dest), dest.stat().st_size, params), rows


@contextmanager
def opened(files, depth, arm):
    if depth not in (4, 9):
        raise ValueError("Unregistered cut")
    parent = z.export.engine().deployment(a.h.MODEL)[1]
    z.export.verify(parent, files)
    with z.export.prior.folder() as out:
        left, rows = write(files[0], out[0], depth, arm)
        right = z.write(files[1], out[1], True, depth)
        info = {
            "model": left[0],
            "adapter": right[0],
            "parameters": left[2] + right[2],
            "bytes": left[1] + right[1],
        }
        z.export.verify(info, out)
        yield out, info, rows
        z.export.verify(info, out)
    z.export.verify(parent, files)
