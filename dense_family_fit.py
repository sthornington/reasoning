"""Decompose the deployed teacher intervention into training-family contributions."""

from pathlib import Path

import dense_resident_fit as r
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c, p, f, m = r.c, r.p, r.f, r.m
ROOT = c.ROOT / "families"
DONE = ROOT / "edits.json"
DOMAINS = f.t.c.DOMAINS
ORDER = (r.PAD, r.EFFECT, r.ZERO, *DOMAINS, r.RESET)


def path(k):
    if k not in ORDER:
        raise ValueError("Unregistered family")
    return ROOT / (k + ".gguf") if k in DOMAINS else r.path(k)


def config():
    return {
        "source": checksum(Path(__file__)),
        "resident": read(r.DONE)["digest"],
        "reference": r.config(),
        "families": list(DOMAINS),
    }


def separate(x, guard, base, goal, names):
    import numpy as np

    if (
        len(names) != len(x)
        or set(names) != set(DOMAINS)
        or any(names.count(k) * len(DOMAINS) != len(x) for k in DOMAINS)
    ):
        raise ValueError("Unbalanced families")
    q = np.linalg.qr(guard.T, mode="reduced")[0]
    z = x - (x @ q) @ q.T
    ridge = p.RIDGE * float(np.sum(z * z) / len(z))
    full, _ = r.weight(z, base, goal, ridge, False)
    zero, _ = r.weight(z, base, np.zeros_like(goal), ridge, False)
    factors = {r.EFFECT: full, r.ZERO: zero}
    components = []
    for k in DOMAINS:
        target = goal * (np.asarray(names) == k)
        delta, _ = r.weight(z, np.zeros_like(base), target, ridge, False)
        direct, _ = r.weight(z, base, goal - target, ridge, False)
        if not np.allclose(full - delta, direct, rtol=1e-9, atol=1e-10):
            raise ValueError("Target intervention did not match")
        factors[k] = direct
        components.append(delta)
    if not np.allclose(zero + np.sum(components, axis=0), full, rtol=1e-9, atol=1e-10):
        raise ValueError("Contribution mismatch")
    return {k: v.astype("<f2") for k, v in factors.items()}


def checked(file=DONE):
    data = m.load(file, config())
    if (
        set(data) != set(DOMAINS)
        or len({z["sha256"] for z in data.values()}) != len(DOMAINS)
        or any(
            checksum(path(k)) != z["sha256"]
            or path(k).stat().st_size != path(r.EFFECT).stat().st_size
            or not 0 < z["change"] < 1e6
            for k, z in data.items()
        )
    ):
        raise ValueError("Changed family intervention")
    return data


def run():
    if DONE.exists():
        return checked()
    import numpy as np

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    r.checked()
    inputs = c.captured()
    cases = f.t.panels()
    items = cases[f.t.FIT]
    before = f.t.checked(f.t.config(cases), cases, f.t.FIT)
    after = f.h.checked(f.h.config(), f.h.TRAIN)
    keep, _ = f.mask(after["rows"], items)
    if not keep.all() or after["prompts"] != digest([q.prompt for q in items]):
        raise ValueError("Unpaired families")
    goals, _ = f.targets(before["runs"], after["runs"], after["rows"], keep)
    raw = (
        np.fromfile(c.SEEN.with_suffix(".bin"), dtype="<f4")
        .reshape(p.N, 2 * p.D)
        .astype("d")
    )
    x = raw[:, : p.D] / np.sqrt(
        np.mean(raw[:, p.D :] ** 2, axis=1, keepdims=True) + 1e-5
    )
    base = np.asarray([s[0] - s[1] for _, _, s in inputs["rows"]])
    weights = separate(
        x, r.g.features(c.PAD)[0][:512], base, goals[f.POST], [q.domain for q in items]
    )
    gg = bit_tensors.library()
    target = f.prior.A
    ref = load(gg, path(r.EFFECT))
    for key in (r.EFFECT, r.ZERO):
        if not np.array_equal(load(gg, path(key))[target][4], weights[key]):
            raise ValueError("Original row did not replay")
    result = {}
    for k in DOMAINS:
        mats = {**ref, target: ref[target].copy()}
        mats[target][4] = weights[k]
        dest = path(k)
        save_adapter(gg, dest, mats, len(mats))
        restored = load(gg, dest)
        diff = restored[target][4].astype("d") - ref[target][4]
        restored[target][4] = ref[target][4]
        if restored.keys() != ref.keys() or any(
            not np.array_equal(restored[n], a) for n, a in ref.items()
        ):
            raise ValueError("Change outside chosen input row")
        result[k] = {"sha256": checksum(dest), "change": float(np.linalg.norm(diff))}
    m.save(DONE, cfg, result, checked)
    print("Verified four family edits and both original factors", flush=True)


def job():
    from campaign import Work

    return Work(
        "resident-family-fit", DONE, ("./torch-run", "dense_family_fit.py"), (r.DONE,)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
