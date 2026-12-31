"""Export equal-size placement changes and compare the physical files with gate masks."""

import sys
from pathlib import Path

import dense_source_swap as m
from binding_portable import checksum
from width_study import read

orig, rank, c, s = m.pack, m.rank, m.c, m.s
ROOT = m.ROOT / "export"
DONE, TEST = ROOT / "deployments.json", ROOT / "probes.json"
BASE = rank.STRONG
ORDER = (BASE, *m.ARMS)


def paths(arm):
    if arm == BASE:
        return orig.paths(BASE)
    if arm not in m.ARMS:
        raise ValueError("Unknown deployment")
    return ROOT / (arm + ".gguf"), ROOT / (arm + ".adapter.gguf")


def config():
    return {
        "program": checksum(Path(__file__)),
        "fit": read(m.FIT)["digest"],
        "original": read(orig.DONE)["digest"],
        "writer": checksum(Path(orig.__file__)),
    }


def exported(path=DONE):
    plans, _ = m.frozen()
    base = orig.checked()[BASE]
    data = c.load(path, config())
    if set(data) != set(plans):
        raise ValueError("Missing files")
    for arm, rec in data.items():
        if any(rec[k] != v for k, v in orig.shape(plans[arm]).items()) or (
            rec["bytes"] != base["bytes"]
            or rec["parameters"] != base["parameters"]
            or sum(x.stat().st_size for x in paths(arm)) != base["bytes"]
        ):
            raise ValueError("Changed budget")
    if len({info["model"] for info in (base, *data.values())}) != 4:
        raise ValueError("Duplicated base weights")
    return {BASE: base, **data}


def verify(arm):
    info = exported()[arm]
    if [checksum(x) for x in paths(arm)] != [info["model"], info["adapter"]]:
        raise ValueError("Changed physical cut")
    return info


def build():
    import bit_tensors

    if DONE.exists():
        return exported()
    ROOT.mkdir(parents=True, exist_ok=True)
    gg = bit_tensors.library()
    plans, _ = m.frozen()
    cfg = config()
    parents = [gg.GGUFReader(str(x)) for x in s.verify(s.WIDE)]
    keeps = orig.keep_ids()
    files = {}
    for arm in m.ARMS:
        files[arm] = orig.export(gg, parents, keeps, plans[arm], paths(arm))
        print("Verified", arm, files[arm]["bytes"], plans[arm], flush=True)
    s.verify(s.WIDE)
    c.save(DONE, cfg, files, exported)


def audit_config():
    return {
        **m.config(),
        "exports": read(DONE)["digest"],
        "program": checksum(Path(__file__)),
    }


def validate(results):
    _, fit = m.frozen()
    half = m.cases.HALF
    plans = exported()
    if set(results) != {"gated", "physical", "parent"}:
        raise ValueError("Unexpected probe")
    m.validate(results["parent"], 2 * half)
    if results["parent"][:half] != fit[0]:
        raise ValueError("Reference drift")
    for kind in ("gated", "physical"):
        if set(results[kind]) != set(ORDER):
            raise ValueError("Incomplete comparison")
        for arm, rows in results[kind].items():
            m.validate(rows, 2 * half)
            if (
                kind == "gated"
                and arm != m.TWO
                and rows[:half] != fit[m.mask(plans[arm]["layers"])]
            ):
                raise ValueError("Fitting probe did not repeat")


def audited(path=TEST):
    results = c.load(path, audit_config())
    validate(results)
    return results


def audit():
    if TEST.exists():
        return audited()
    cfg = audit_config()
    inputs = m.cases.checked()
    plans = exported()
    masks = {arm: m.mask(plans[arm]["layers"]) for arm in ORDER}
    gated = m.measure(s.verify(s.WIDE), inputs, [0, *masks.values(), 0], "gated", True)
    s.verify(s.WIDE)
    physical = {}
    for arm in (*ORDER, BASE):
        verify(arm)
        rows = m.measure(paths(arm), inputs, [0, 0], "physical-" + arm, False)[0]
        if physical.setdefault(arm, rows) != rows:
            raise ValueError("Reopened Contrast differs")
        verify(arm)
        print(
            "Verified",
            arm,
            "choice differences",
            sum(a[0] != b[0] for a, b in zip(gated[masks[arm]], rows, strict=True)),
            flush=True,
        )
    data = {
        "gated": {arm: gated[k] for arm, k in masks.items()},
        "physical": physical,
        "parent": gated[0],
    }
    validate(data)
    c.save(TEST, cfg, data, audited)


def jobs():
    from campaign import Work

    yield Work(
        "source-swap-export", DONE, ("./run-block-cut", "--source-swap"), (m.FIT,)
    )
    yield Work(
        "source-swap-audit",
        TEST,
        (*rank.g.c.d.job().command[:-2], "dense_source_pack.py", "audit"),
        (DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        audit() if sys.argv[1:] == ["audit"] else build()
