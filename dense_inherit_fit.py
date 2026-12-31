"""Cross the inherited and independently trained components of a real GGUF adapter."""

import sys
from pathlib import Path

import dense_budget_pack as packed
import dense_clutter_fit as base
import dense_rebalance_pack as guided
from binding_portable import checksum
from skills_probe import digest
from width_study import read

cap, c, t = base.cap, base.c, base.cap.t
A, B = base.prior.A, base.prior.B
FILES = base.FILES
VERDICT, ALL, CITATION = RULES = ("verdict", "inherited", "citation")
RESET = "revert"
ARMS = (*RULES, RESET)
SPAN = {VERDICT: (4, 6), CITATION: (6, 19), ALL: (4, 19)}


def marker(k):
    return base.marker(k).parent / "inherit" / "fit.json"


def path(k, arm):
    if arm not in RULES:
        raise ValueError("Unknown intervention")
    return marker(k).parent / (arm + ".gguf")


def config(k):
    def record(name):
        source, joint, _, _ = cap.models(name)
        return [read(s.marker(name))["digest"] for s in (source, joint)]

    return {
        "driver": checksum(Path(__file__)),
        "layout": k,
        "compact": record(k),
        "wide": record(cap.WIDE),
        "plans": [checksum(Path(p.__file__)) for p in (packed, guided, cap)],
        "writer": checksum(Path("rule_vote_rank.py")),
    }


def slice_donor(full, compact, sections, keep):
    import numpy as np

    if full.keys() != compact.keys() or full.keys() != sections.keys():
        raise ValueError("Different adapters")
    if len(keep) != 26 or any(
        len(ids) != len(set(ids)) or not ids or min(ids) < 0 or max(ids) >= 33
        for ids in keep
    ):
        raise ValueError("Invalid channel indices")
    sliced = {}
    for key, tensor in full.items():
        j = sections[key]
        if j is not None and key.endswith("lora_a"):
            if tensor.shape[1] != 8448:
                raise ValueError("Wrong source width")
            tensor = tensor[:, packed.alloc.g.m.columns(keep[j])]
        target = compact[key]
        if (
            tensor.shape != target.shape
            or tensor.dtype != target.dtype
            or not np.isfinite(tensor).all()
            or not np.isfinite(target).all()
        ):
            raise ValueError("Incompatible adapter tensor")
        if key not in (A, B) and not np.array_equal(tensor, target):
            raise ValueError("Different upstream adapter")
        sliced[key] = tensor
    active = []
    for key in (A, B):
        x, y = sliced[key], compact[key]
        if key == B:
            x, y = x.T, y.T
        if (
            x.shape[0] != 32
            or not np.array_equal(x[:4], y[:4])
            or np.any(x[19:])
            or np.any(y[19:])
        ):
            raise ValueError("Changed original or unused rank")
        active.append(np.flatnonzero(np.any(x != y, axis=1)).tolist())
    changed = sorted(set(active[0] + active[1]))
    if not {4, 5} <= set(changed) or max(changed) < 6:
        raise ValueError("Missing contrast")
    return sliced, changed


def cross(compact, sliced, arm):
    # Move both factors of each rank term together, preserving its learned scale.
    lo, hi = SPAN[arm]
    a, b = compact[A].copy(), compact[B].copy()
    a[lo:hi] = sliced[A][lo:hi]
    b[:, lo:hi] = sliced[B][:, lo:hi]
    return {**compact, A: a, B: b}


def plan(k):
    return (guided.allocations(23) if k == cap.GUIDED else packed.alloc.checked())[k][
        "keep"
    ]


def checked(k, file=None):
    doc = c.load(file or marker(k), config(k))
    joint = cap.models(k)[1]
    baseline = joint.checked(k)["edits"][joint.JOINT]
    edits = doc["edits"]
    if (
        set(edits) != set(RULES)
        or doc["groups"] != digest(plan(k))
        or not {4, 5} < set(doc["changed"]) <= set(range(4, 19))
        or len({baseline["adapter"], *(v["adapter"] for v in edits.values())}) != 4
    ):
        raise ValueError("Invalid factorial comparison")
    for arm, edit in edits.items():
        if (
            any(edit[key] != baseline[key] for key in ("model", "bytes", "parameters"))
            or path(k, arm).stat().st_size != joint.path(k, joint.JOINT).stat().st_size
            or checksum(path(k, arm)) != edit["adapter"]
        ):
            raise ValueError("Different physical deployment")
    return doc


def run(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    gg = bit_tensors.library()
    keep = plan(k)
    info, (_, small) = cap.stage(k).prior.pack.verify(k)
    _, (_, large) = cap.stage(cap.WIDE).prior.pack.verify(cap.WIDE)
    source = cap.models(k)[0].checked(k)["tokens"]
    if (
        len(source) != 15
        or source != cap.models(cap.WIDE)[0].checked(cap.WIDE)["tokens"]
        or info["widths"] != [256 * len(ids) for ids in keep]
    ):
        raise ValueError("Incompatible layout or response vocabulary")
    tensors = gg.GGUFReader(str(large)).tensors
    full = {v.name: v.data for v in tensors}
    sections = {v.name: packed.p.section(v) for v in tensors}
    compact = {v.name: v.data for v in gg.GGUFReader(str(small)).tensors}
    sliced, changed = slice_donor(full, compact, sections, keep)
    edits = {}
    marker(k).parent.mkdir(exist_ok=True, parents=True)
    for arm in RULES:
        dest = path(k, arm)
        new = cross(compact, sliced, arm)
        save_adapter(gg, dest, new, len(new))
        exported = {v.name: v.data for v in gg.GGUFReader(str(dest)).tensors}
        expected = sliced if arm == ALL else new
        if expected.keys() != exported.keys() or any(
            v.dtype != exported[key].dtype or not np.array_equal(v, exported[key])
            for key, v in expected.items()
        ):
            raise ValueError("Changed export")
        edits[arm] = {
            **{q: info[q] for q in ("model", "parameters", "bytes")},
            "adapter": checksum(dest),
        }
    doc = {"groups": digest(keep), "changed": changed, "edits": edits}
    c.save(marker(k), cfg, doc, lambda p: checked(k, p))
    print("Verified", k, "changed rank indices", changed, info["bytes"], flush=True)


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "inherit-fit-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--inherit-fit", k),
            tuple(cap.models(name)[1].marker(name) for name in (k, cap.WIDE)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
