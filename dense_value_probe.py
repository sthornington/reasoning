"""Test localized activation changes and exported V weights under the same runner."""

import math
import secrets
import sys
from pathlib import Path
from time import monotonic

import dense_partial_fit as z
import dense_value_fit as v
from binding_portable import checksum
from skills_probe import digest
from width_study import read

s = v.s
ROOT = v.ROOT / "predictions"
BACK = "restore"
SPLIT = (s.SELF, *v.STATES, s.VALUES, s.RESET)
NATIVE = (s.RAW, *v.WEIGHTS, BACK)


INPUTS = ROOT / "inputs.json"


def examples(seeds):
    qs, _ = s.f.panel(tuple(seeds[:2]))
    extra = z.t.samples(seeds[2])[192:]
    if len(seeds) != 3 or any(
        q.group != r.group or q.answer == r.answer
        for q, r in zip(extra[::2], extra[1::2], strict=True)
    ):
        raise ValueError("Unpaired logic")
    cases = [*qs, *extra]
    reserved = {q.prompt for q in (*s.f.dataset()[0][0], *z.t.study()[0])}
    if len({q.prompt for q in cases} - reserved - s.f.excluded()) != 256:
        raise ValueError("Repeated prompts")
    return cases


def panel(file=INPUTS):
    rec = read(file)
    qs = examples(rec["seeds"])
    prompts = s.live.pr.prompts(qs, [])
    if digest((prompts, rec["ids"])) != rec["digest"] or digest(qs) != rec["cases"]:
        raise ValueError("Changed input panel")
    encoded = dict(zip(prompts, rec["ids"], strict=True))
    ids = [encoded[(s.live.DIRECT, q.prompt)] for q in qs]
    sections = s.cases()[0]
    if (
        len(ids) != 256
        or len(set(map(tuple, ids))) != 256
        or any(
            s.boundary(x) != sections[0] or x[-1] != 34 or len(x) + len(z.END) > 512
            for x in ids
        )
    ):
        raise ValueError("Unmatched histories")
    return [x + z.END for x in ids]


def prepare():
    if INPUTS.exists():
        return panel()
    ROOT.mkdir(exist_ok=True, parents=True)
    for _ in range(64):
        seeds = [secrets.randbits(32) for _ in range(3)]
        try:
            qs = examples(seeds)
        except ValueError:
            continue
        tokens = s.f.h.repeat.tokenize((qs, []))
        tmp = INPUTS.with_suffix(".pending")
        s.f.write(tmp, {"seeds": seeds, "cases": digest(qs), **tokens})
        ids = panel(tmp)
        tmp.replace(INPUTS)
        print("Verified held-out histories", len(ids), flush=True)
        return ids
    raise ValueError("Failed to find separate questions")


def modes(k):
    s.marker(k)
    return (s.SELF, s.RAW) if k == s.WIDE else (*SPLIT, *NATIVE)


def marker(k):
    s.marker(k)
    return ROOT / (k + ".json")


def path(k, m):
    if m not in modes(k):
        raise ValueError("Unexpected layout")
    return ROOT / (k + "-" + m + ".f32")


def config(k):
    return {
        "driver": checksum(Path(__file__)),
        "layout": k,
        "model": s.config(k),
        "fit": read(v.READY)["digest"],
        "inputs": digest(panel()),
    }


def condition(k, m):
    model, adapter = s.files(k)[0]
    if m not in modes(k):
        raise ValueError("Unexpected measurement")
    bank = "-"
    if m in SPLIT:
        bank = v.dest(k, m) if m in v.STATES else s.state(k, m)
    elif m in v.WEIGHTS:
        adapter = v.dest(k, m)
    return (model, adapter), bank


def protected(raw, new, sections):
    prior = list(s.split(raw, sections))
    after = list(s.split(new, sections))
    if prior != after:
        raise ValueError("Changed cache layout")
    changed = []
    for g, j, lo, _, hi in prior:
        if raw[lo:hi] != new[lo:hi]:
            if j < v.LAYER or (j == v.LAYER and g == s.KEYS):
                raise ValueError("Unexpected upstream changes")
            if j == v.LAYER:
                changed.append(g)
    if changed != [s.VALUES] * 3:
        raise ValueError("Edited model did not change values")


def checked(k, file=None, deep=False):
    data = s.c.load(file or marker(k), config(k))
    if set(data) != set(modes(k)):
        raise ValueError("Missing conditions")
    for m, row in data.items():
        p = path(k, m)
        paths, _ = condition(k, m)
        if (
            not 0 < row["seconds"] < math.inf
            or p.stat().st_size != math.prod(v.prior.d.COUNTS) * 4
            or row["bytes"] != sum(f.stat().st_size for f in paths)
            or set(row["buffers"]) != {"KV", "model", "adapter", "compute"}
            or any(not 0 < num < math.inf for num in row["buffers"].values())
            or (deep and checksum(p) != row["logits"])
        ):
            raise ValueError("Invalid native measurement")
        if m in v.WEIGHTS and checksum(p.with_suffix(".bin")) != row["state"]:
            raise ValueError("Changed activation")
    if k != s.WIDE:
        for arms in (SPLIT, NATIVE):
            first, last = [data[arms[i]] for i in (0, -1)]
            if first["logits"] != last["logits"] or first["buffers"] != last["buffers"]:
                raise ValueError("Failed rollback")
    return data


def probe(k):
    if marker(k).exists():
        return checked(k, deep=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(k)
    v.checked()
    s.checked(k)
    saved = s.verify(k)
    ids = panel()
    secs = s.cases()[0]
    raw = s.state(k, s.SELF).read_bytes()
    results = {}
    for m in modes(k):
        output = path(k, m)
        files, bank = condition(k, m)
        rec = {"bytes": sum(f.stat().st_size for f in files)}
        if m in v.WEIGHTS:
            file = output.with_suffix(".bin")
            s.call(files, ("extract", file), secs, file.with_suffix(".cache.log"))
            protected(raw, file.read_bytes(), secs)
            rec["state"] = checksum(file)
        begin = monotonic()
        amount = s.call(
            files, ("measure", bank, output), ids, output.with_suffix(".log")
        )
        results[m] = {
            **rec,
            "seconds": monotonic() - begin,
            "logits": checksum(output),
            "buffers": amount,
        }
        print("Verified histories", k, m, len(ids), flush=True)
    v.checked()
    s.checked(k)
    if s.verify(k) != saved or cfg != config(k):
        raise ValueError("Deployment drift")
    s.c.save(marker(k), cfg, results, lambda file: checked(k, file, deep=True))


def jobs():
    from campaign import Work

    yield Work(
        "value-fit", v.READY, ("./torch-run", "dense_value_fit.py"), (v.prior.DONE,)
    )
    yield Work(
        "value-inputs",
        INPUTS,
        ("./torch-run", "dense_value_probe.py", "prepare"),
        (s.f.INPUTS, z.t.INPUTS),
    )
    base = (*s.c.d.job().command[:-2], "dense_value_probe.py")
    for k in s.LAYOUTS:
        after = () if k == s.WIDE else (marker(s.WIDE),)
        yield Work(
            "value-probe-" + k,
            marker(k),
            (*base, k),
            (v.READY, INPUTS, *after),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "prepare":
            prepare()
        else:
            probe(sys.argv[1])
