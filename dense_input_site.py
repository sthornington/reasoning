"""Intersect the exploratory checks and edit only the shared passing site."""

from pathlib import Path

import dense_input_family as f
from binding_portable import checksum
from width_study import read

a, b = f.a, f.b
e, c, j, d, cap = a.e, a.c, a.j, a.d, a.cap
ROOT = a.ROOT / "single"
SCRIPT = Path(__file__)
DONE = ROOT / "deployment.json"
WIDTHS, EDITS, RESTORE, key = a.WIDTHS, a.EDITS, a.RESTORE, a.key
PANELS = (a, b, f)
LAYER = 2


def files(w, m):
    model, adapter = a.files(w, RESTORE)
    return model, adapter if m == RESTORE else ROOT / (key(w, m) + ".gguf")


def selection(records):
    if len(records) != 3 or any(t["pass"] for t in records):
        raise ValueError("Expected three unsuccessful complete edits")
    return sorted(
        set.intersection(
            *(
                {s["layer"] for s in r["sites"] if a.passes(s["errors"])}
                for r in records
            )
        )
    )


def config():
    selected = selection([p.checked() for p in PANELS])
    if selected != [LAYER]:
        raise ValueError("Unstable site choice")
    return {
        "source": checksum(SCRIPT),
        "basis": f.config(),
        "sorts": [read(p.DONE)["digest"] for p in PANELS],
        "selected": selected,
        "exploratory": True,
    }


def checked(file=DONE, verify=False):
    data = c.load(file, config())
    targets = j.checked(verify=verify)
    if set(data) != {key(w, m) for w in WIDTHS for m in (*EDITS, RESTORE)}:
        raise ValueError("Missing exports")
    for w in WIDTHS:
        original = targets[j.key(w, j.JOINT)]
        if data[key(w, RESTORE)] != original:
            raise ValueError("Rollback identity")
        seen = set()
        for m in (*EDITS, RESTORE):
            info = data[key(w, m)]
            base, adapter = files(w, m)
            sha = info["adapter"]
            if (
                info != {**original, "adapter": sha}
                or sha in seen
                or base.stat().st_size + adapter.stat().st_size != info["bytes"]
                or verify
                and checksum(adapter) != sha
            ):
                raise ValueError("Size or identity changed")
            seen.add(sha)
    return data


def run():
    import numpy as np

    import bit_tensors

    if DONE.exists():
        return checked(verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    cap.wide.checked()
    cap.wide.native.checked()
    e.checked(verify=True)
    parent = j.checked(verify=True)
    gg = bit_tensors.library()
    old, joint = (j.load(gg, j.files(a.WIDE, v)[1]) for v in (j.RESTORE, j.JOINT))
    soft = j.load(gg, e.files(a.WIDE, a.SOFT)[1])
    left, right = cap.p.f.names(LAYER)
    x = cap.f.s.ordered(*cap.data(cap.WIDE, cap.ON), LAYER)
    base, target = old[left].astype(float), joint[left].astype(float)
    learned = a.train(x[list(a.SAMPLED), :512], x[1, :512], base, target, a.labels())
    measured = a.evaluate(
        x[list(a.SAMPLED), 512:],
        x[1, 512:],
        base,
        target,
        old[right],
        {**learned, a.SOFT: soft[left]},
    )
    saved = next(z for z in a.checked()["sites"] if z["layer"] == LAYER)
    if not a.passes(measured["errors"]) or any(
        not np.allclose(v, saved["errors"][k], rtol=1e-9, atol=1e-14)
        for k, v in measured["errors"].items()
    ):
        raise ValueError("Replay differs")
    data = {}
    for w in WIDTHS:
        src = parent[j.key(w, j.JOINT)]
        data[key(w, RESTORE)] = src
        before = j.load(gg, files(w, RESTORE)[1])
        if not np.array_equal(before[left], joint[left]):
            raise ValueError("Incompatible transfer")
        for m in EDITS:
            dest = files(w, m)[1]
            sha = e.write(gg, files(w, RESTORE)[1], dest, {left: learned[m]})
            after = j.load(gg, dest)
            changed = [k for k in before if before[k].tobytes() != after[k].tobytes()]
            if changed != [left] or after[left].tobytes() != learned[m].tobytes():
                raise ValueError("Unmatched tensor")
            data[key(w, m)] = {**src, "adapter": sha}
    c.save(DONE, cfg, data, lambda t: checked(t, True))
    print(
        "Verified six single-tensor exports with original parameter counts and bytes",
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "input-sort-site",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--input-site"),
        tuple(p.DONE for p in PANELS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
