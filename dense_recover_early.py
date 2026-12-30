"""Localize early instability by removing individual repair factors at fixed size."""

import sys
from array import array
from pathlib import Path

import dense_recover_trial as v
from binding_portable import checksum
from width_study import read

p, c = v.p, v.c
ROOT = p.ROOT / "early"
DONE = ROOT / "weights.json"
LAYOUTS = (p.RAW_FIT, p.FIT)
MASKS = (*range(1, 9), 0)
SINGLE = (1, 2, 4)
PICK = "selected"
TOOLS = (PICK, "early", "downstream", "reopen")
LOCK = ROOT / "selection.json"


def code(layout, mask):
    if layout not in LAYOUTS or mask not in MASKS:
        raise ValueError("Unknown intervention")
    return layout + "-" + str(mask)


def path(layout, mask):
    key = code(layout, mask)
    return ROOT / (key + ".gguf") if mask else p.paths(layout)[1]


def marker(layout, mask):
    return ROOT / (code(layout, mask) + ".json")


def setup():
    return {
        "program": checksum(Path(__file__)),
        "study": read(p.DONE)["digest"],
        "measurements": [read(v.marker(k, v.TRACE))["digest"] for k in v.ORDER],
    }


def files(file=DONE):
    data = c.load(file, setup())
    if (
        set(data) != {code(k, m) for k in LAYOUTS for m in MASKS}
        or len(set(data.values())) != 18
    ):
        raise ValueError("Missing or repeated interventions")
    return data


def build():
    if DONE.exists():
        return files()
    import numpy as np

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = setup()
    gg = bit_tensors.library()
    info = {}
    for k in LAYOUTS:
        p.verify(k)
        src = load(gg, path(k, 0))
        for mask in MASKS:
            file = path(k, mask)
            mats = {n: x.copy() for n, x in src.items()}
            for i in range(4):
                if mask & (1 << i):
                    a, b = p.f.names(i)
                    mats[a][4:] = 0
                    mats[b][:, 4:] = 0
            if mask:
                save_adapter(gg, file, mats, len(src))
            back = load(gg, file)
            if (
                back.keys() != src.keys()
                or file.stat().st_size != path(k, 0).stat().st_size
                or any(not np.array_equal(x, back[n]) for n, x in mats.items())
            ):
                raise ValueError("Wrong early mask")
            info[code(k, mask)] = checksum(file)
    c.save(DONE, cfg, info, files)
    print("Verified early controls", len(info), flush=True)


def metrics(raw, full, mask):
    # Last position after FF 2, after attention 3 and after FF 3.
    prefix = (
        (2 * ((mask & -mask).bit_length() - 1) + 1) * 3072 * 4
        if mask
        else c.trace.STRIDE
    )
    reference, delta = [0.0] * 3, [0.0] * 3
    with (
        c.BINARY.open("rb") as base,
        full.open("rb") as orig,
        raw.open("rb") as current,
    ):
        base.seek(512 * c.trace.STRIDE)
        for _ in range(256):
            source = base.read(c.trace.STRIDE)
            x = orig.read(c.trace.STRIDE)
            y = current.read(c.trace.STRIDE)
            if len(y) != c.trace.STRIDE or x[:prefix] != y[:prefix]:
                raise ValueError("Pre-intervention state changed")
            for j in range(3):
                pos = (5 + j) * 3072 * 4
                a, b = [array("f", q[pos : pos + 3072 * 4]) for q in (source, y)]
                reference[j] += sum(u * u for u in a)
                delta[j] += sum((u - w) ** 2 for u, w in zip(a, b, strict=True))
        if current.read(1):
            raise ValueError("Unpaired trace")
    return [a / b for a, b in zip(delta, reference, strict=True)]


def cfg(k, m):
    return {
        "program": setup(),
        "weights": read(DONE)["digest"],
        "adapter": files()[code(k, m)],
        "layout": k,
        "mask": m,
    }


def measured(k, m, file=None):
    data = c.load(file or marker(k, m), cfg(k, m))
    if len(data["errors"]) != 5 or not all(0 <= z < 1e7 for z in data["errors"]):
        raise ValueError("Invalid layer metric")
    if not m and data["binary"] != read(v.marker(k, v.TRACE))["data"]["states"]:
        raise ValueError("Restoration failed")
    return data


def measure(k, m):
    dest = marker(k, m)
    if dest.exists():
        return measured(k, m)
    info = cfg(k, m)
    base, tool = p.paths(k)[0], path(k, m)
    source = p.verify(k)
    original = v.marker(k, v.TRACE).with_suffix(".bin")
    v.traced(k)
    raw = dest.with_suffix(".bin")
    if checksum(tool) != info["adapter"]:
        raise ValueError("Unexpected mask")
    c.d.capture_file(base, source["model"], c.d.inputs(), raw, adapter=tool, held=True)
    early = metrics(raw, original, m)
    last = v.error(v.vectors(c.BINARY, 512), v.vectors(raw, 0))
    if checksum(tool) != info["adapter"]:
        raise ValueError("Changed mask")
    c.save(
        dest,
        info,
        {"errors": early + last, "binary": checksum(raw)},
        lambda tmp: measured(k, m, tmp),
    )
    print("Verified early intervention", k, m, early + last, flush=True)


def rank(vals):
    return min(SINGLE, key=lambda m: (vals[m][1], m))


def choices():
    return {k: rank({m: measured(k, m)["errors"] for m in SINGLE}) for k in LAYOUTS}


def freeze(file=LOCK):
    spec = {"study": setup(), "baseline": read(DONE)["digest"]}
    if file.exists():
        data = c.load(file, spec)
        if data != choices():
            raise ValueError("Altered selection")
        return data
    c.save(file, spec, choices(), freeze)
    return freeze(file)


def tool_marker(k, arm):
    if k not in LAYOUTS or arm not in TOOLS:
        raise ValueError("Unknown test")
    return ROOT / ("tools-" + k + "-" + arm + ".json")


def mask_for(arm):
    if not LOCK.exists():
        raise ValueError("Unregistered selection")
    return dict(zip(TOOLS, (freeze()[LAYOUTS[0]], 7, 8, 0), strict=True))[arm]


def tool_cfg(key, mode):
    k, arm = key.split("/")
    m = mask_for(arm)
    return {
        **v.config(k, mode),
        "role": "early-" + k + "-" + arm,
        "adapter": files()[code(k, m)],
        "removal": cfg(k, m),
        "choice": read(LOCK)["digest"],
    }


def checked(key, mode=v.TOOLS, file=None):
    k, arm = key.split("/")
    doc = read(file or tool_marker(k, arm))
    scores = v.t.groups(doc, tool_cfg(key, mode))
    if arm == "reopen" and v.t.replay(doc, "direct") != v.t.replay(
        read(v.marker(k, mode)), "direct"
    ):
        raise ValueError("Failed tool replay")
    return scores


def trial(k, arm):
    dest = tool_marker(k, arm)
    key = k + "/" + arm
    if dest.exists():
        return checked(key)
    v.t.evaluate(
        key, v.TOOLS, p.paths(k)[0], dest, path(k, mask_for(arm)), tool_cfg, checked
    )


def jobs():
    from campaign import Work

    file = "dense_recover_early.py"
    cmd = (*c.d.job().command[:-2], file)
    yield Work(
        "early-repair-files",
        DONE,
        ("./torch-run", file, "build"),
        (v.marker(p.RESET, v.TRACE),),
    )
    prev = DONE
    for k in LAYOUTS:
        for m in MASKS:
            dest = marker(k, m)
            yield Work("early-repair-" + code(k, m), dest, (*cmd, k, str(m)), (prev,))
            prev = dest
    yield Work("early-repair-lock", LOCK, ("python3", file, "select"), (prev,))
    prev = LOCK
    for k in LAYOUTS:
        for arm in TOOLS:
            dest = tool_marker(k, arm)
            yield Work(
                "early-repair-" + k + "-" + arm,
                dest,
                (*cmd, k, arm),
                (prev, v.marker(p.RESET, v.TOOLS)),
            )
            prev = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        elif sys.argv[1] == "select":
            freeze()
        elif sys.argv[2] in TOOLS:
            trial(*sys.argv[1:])
        else:
            measure(sys.argv[1], int(sys.argv[2]))
