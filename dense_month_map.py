"""Transfer adapter coordinates across an isolated date or record permutation."""

import itertools
import math
import struct
import sys
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import dense_finish_probe as p
import dense_month_cases as m
from binding_portable import checksum
from width_study import read

ROOT = m.ROOT / "map"
FIT, TEST = (ROOT / (k + ".json") for k in ("fit", "check"))
WIDE = p.a.WIDE
u, c = m.u, m.c
LAYERS = tuple(p.SITES)


def donors(src, ids, permutation):
    if sorted(permutation) != list(range(len(ids))) or any(
        i == j or permutation[j] != i for i, j in enumerate(permutation)
    ):
        raise ValueError("Unpaired donor")
    offsets = [0]
    for x in ids:
        offsets.append(offsets[-1] + 16 * (15 * len(x) + 1))
    if offsets[-1] != len(src):
        raise ValueError("Incomplete capture")
    parts = [src[a:b] for a, b in itertools.pairwise(offsets)]
    out = bytearray()
    for i, j in enumerate(permutation):
        if len(ids[i]) != len(ids[j]):
            raise ValueError("Unequal token counts")
        first = next(
            (k for k, (x, y) in enumerate(zip(ids[i], ids[j], strict=True)) if x != y),
            None,
        )
        if first is None:
            raise ValueError("Identical prompts")
        n = 16 * len(ids[i])
        # Layer 25 is computed only for the last position.
        for k in range(15):
            prefix = slice(k * n, k * n + 16 * first)
            if parts[i][prefix] != parts[j][prefix]:
                raise ValueError("Coordinates changed before the token")
        out.extend(parts[j])
    return out


def last_coordinates(src, ids):
    offset = 0
    rows = []
    for seq in ids:
        layers = []
        for k in LAYERS:
            offset += 16 * (1 if k == 25 else len(seq))
            layers.append(list(struct.unpack_from("<4f", src, offset - 16)))
        rows.append(layers)
    if offset != len(src):
        raise ValueError("Unexpected projection length")
    return rows


def contrast(qs, base, patched, kind):
    values = {-2: [], 0: [], 2: []}
    for q, orig, update in zip(qs, base, patched, strict=True):
        _, flip, reverse, chosen, above, step = q["key"]
        delta = ((update[0] - update[1]) - (orig[0] - orig[1])) / 2
        if kind == m.MONTH:
            donor_high = flip == (chosen)
            positive = donor_high == bool(above)
        elif kind == m.ORDER:
            donor_first = reverse != chosen
            positive = donor_first == (q["gold"] == "YES")
        else:
            raise ValueError("Unknown intervention")
        values[step].append(delta if positive else -delta)
    if any(len(x) != 16 for x in values.values()):
        raise ValueError("Incomplete thresholds")
    low, middle, high = map(fmean, values.values())
    return middle - (low + high) / 2 if kind == m.MONTH else (middle + low + high) / 3


def summarize(batch, raw, layers):
    if set(raw) != {"base", "coordinates", *m.KINDS}:
        raise ValueError("Missing swap")
    if len(raw["coordinates"]) != m.N or any(
        len(v) != len(LAYERS)
        or any(len(x) != 4 or not all(map(math.isfinite, x)) for x in v)
        for v in raw["coordinates"]
    ):
        raise ValueError("Missing final coordinates")
    base = p.validate(raw["base"])
    effects = {}
    for kind in m.KINDS:
        if set(raw[kind]) != {str(k) for k in layers}:
            raise ValueError("Incomplete layer test")
        effects[kind] = {
            k: contrast(batch, base, p.validate(raw[kind][str(k)]), kind)
            for k in layers
        }
    return effects


def select(results):
    profiles = {
        kind: {k: fmean(rec[kind][k] for rec in results) for k in LAYERS}
        for kind in m.KINDS
    }
    choices = {
        kind: min(LAYERS, key=lambda k, kind=kind: (-profiles[kind][k], k))
        for kind in m.KINDS
    }
    choices["weak"] = min(
        LAYERS, key=lambda k: (sum(abs(profiles[t][k]) for t in m.KINDS), k)
    )
    return choices


def config(check):
    if (
        (p.a.p.paths(WIDE)[0], p.f.path(WIDE, p.EDIT)) != u.paths(u.D)
        or any(p.f.rank(WIDE, k) != 4 for k in LAYERS)
        or len(LAYERS) != 16
        or LAYERS[-1] != 25
    ):
        raise ValueError("Incompatible physical model")
    model = u.verify(u.D)
    return {
        "driver": checksum(Path(__file__)),
        "probe": p.built()["binary"],
        "cases": m.setup(),
        "data": read(m.READY)["digest"],
        "model": model["model"],
        "adapter": model["adapter"],
        "selection": read(FIT)["digest"] if check else None,
    }


def checked(check=False, path=None):
    results = c.load(path or (TEST if check else FIT), config(check))
    first = 8 if check else 0
    data = m.checked()[first : first + 8]
    prior = checked()[0] if check else None
    layers = sorted(set(prior.values())) if check else LAYERS
    values = [
        summarize(qs, raw, layers)
        for (qs, _), raw in zip(data, results["runs"], strict=True)
    ]
    choices = prior or select(values)
    if choices != results["choices"]:
        raise ValueError("Changed layer selection")
    return choices, values


def measure(folder, batch, ids, layers):
    adapter = u.paths(u.D)[1]
    src = folder / "coordinates"
    raw = p.capture(WIDE, ids, adapter, folder, "base", dump=src)
    original = src.read_bytes()
    obs = {"base": p.scores(raw), "coordinates": last_coordinates(original, ids)}
    identity = p.capture(WIDE, ids, adapter, folder, "self", [p.ALL], src)
    p.same(identity, 0, raw)
    for kind in m.KINDS:
        switched = folder / kind
        switched.write_bytes(donors(original, ids, m.mapping(batch, kind)))
        masks = [*map(p.single, layers), 0]
        changed = p.capture(WIDE, ids, adapter, folder, "swap", masks, switched)
        p.same(changed, len(layers), raw)
        obs[kind] = {}
        for j, layer in enumerate(layers):
            p.same(changed, j, raw, (2 * layer + 1) * p.ROW)
            obs[kind][str(layer)] = p.scores(changed, j)
    return obs


def run(check):
    path = TEST if check else FIT
    if path.exists():
        return checked(check)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(check)
    first = 8 if check else 0
    data = m.checked()[first : first + 8]
    prior = checked()[0] if check else None
    layers = sorted(set(prior.values())) if check else LAYERS
    part = path.with_suffix(".progress")
    raw = c.load(part, cfg) if part.exists() else []
    views = []
    if len(raw) > len(data):
        raise ValueError("Extra progress")
    for i, (batch, ids) in enumerate(data):
        if i == len(raw):
            with TemporaryDirectory(dir=ROOT) as tmp:
                raw.append(measure(Path(tmp), batch, ids, layers))
            c.save(part, cfg, raw, lambda file: c.load(file, cfg))
        views.append(summarize(batch, raw[i], layers))
        print("Verified month and order swaps", i + 1, flush=True)
    choices = prior or select(views)
    c.save(
        path, cfg, {"runs": raw, "choices": choices}, lambda file: checked(check, file)
    )
    part.unlink(missing_ok=True)
    print("Verified", path.stem, choices, flush=True)


def jobs():
    from campaign import Work

    cmd = (*p.c.d.job().command[:-2], "dense_month_map.py")
    yield Work(
        "month-inputs", m.READY, ("./torch-run", "dense_month_cases.py"), (m.o.INPUTS,)
    )
    yield Work("month-map", FIT, (*cmd, "fit"), (m.READY, p.READY, u.DONE))
    yield Work("month-replicate", TEST, (*cmd, "check"), (FIT,))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run({"fit": False, "check": True}[sys.argv[1]])
