"""Select an equal-cost exchange by its largest loss across six conditions."""

import sys
from pathlib import Path
from statistics import fmean

import dense_card_joint as joint
import dense_operand_axis as a
from binding_portable import checksum
from width_study import read

n, u, m, c = a.n, a.u, a.m, a.c
d = n.d
ROOT = a.ROOT / "guard"
FIT, TEST = ROOT / "fit.json", ROOT / "check.json"
GUARD = "guard"
RULES = (*a.METHODS, GUARD)
CONDITIONS = (
    "No card",
    "Wrong card",
    "Fetch value",
    "Given both",
    "Numerical",
    "Extra record",
)


def split(check):
    start = n.N if check else 0
    xs = d.inputs()[start : start + n.N] + n.inputs()[start : start + n.N]
    if n.N != d.N or len(xs) != a.N or len({tuple(p) for p, _ in xs}) != a.N:
        raise ValueError("Mixed or incomplete histories")
    return xs


def costs(xs, rows, numeric, observed):
    if any(len(x) != a.N for x in (xs, rows, numeric, observed)):
        raise ValueError("Incomplete cost comparison")
    cards = m.losses(xs[: d.N], rows[: d.N])
    clean = n.metrics(xs[d.N :], rows[d.N :])
    return [
        *map(fmean, zip(*cards, strict=True)),
        fmean(q[1] for q in clean),
        a.stats(numeric, observed)[1],
    ]


def differences(scores, reference):
    return [x - y for x, y in zip(scores, reference, strict=True)]


def choose(wide, profiles):
    pairs = a.exchanges(wide)
    if set(profiles) != {0, a.mask(wide), *pairs} or any(
        len(x) != len(CONDITIONS) for x in profiles.values()
    ):
        raise ValueError("Wrong sweep")
    base = profiles[a.mask(wide)]

    def rank(k):
        values = differences(profiles[k], base)
        return max(values), fmean(values), pairs[k]

    drop, add = pairs[min(pairs, key=rank)]
    return sorted((set(wide) - {drop}) | {add})


def cfg(check):
    return {
        "driver": checksum(Path(__file__)),
        "probe": m.config(),
        "axis": read(a.FIT)["digest"],
        "study": checksum(Path(a.__file__)),
        "joint": read(joint.TEST)["digest"],
        "card": read(d.FIT)["digest"],
        "numerical": read(n.FIT)["digest"],
        "card_prompts": read(d.INPUTS)["digest"],
        "clean_prompts": read(n.INPUTS)["digest"],
        "fit": read(FIT)["digest"] if check else None,
        "replications": [read(k)["digest"] for k in (d.CHECK, n.TEST, a.TEST)]
        if check
        else None,
    }


def verify_prior(rows, wide, check):
    card_data = c.load(d.CHECK if check else d.FIT, d.spec(check))["raw"]
    cards = {int(k): v for k, v in card_data.items()}
    start = d.N if check else 0
    masks = joint.layout(d.base_layers(), u.plans())[0]
    for name, values in joint.checked()[1].items():
        expected = values[start : start + d.N]
        if cards.setdefault(masks[name], expected) != expected:
            raise ValueError("Inconsistent reference")
    earlier = n.checked(check)[1]
    if not {0, a.mask(wide)}.issubset(set(cards) & set(earlier) & set(rows)):
        raise ValueError("Missing wide reference or Union")
    for key, measured in rows.items():
        if key in cards and measured[: d.N] != cards[key]:
            raise ValueError("Changed card actions")
        if key in earlier and measured[d.N :] != earlier[key][-n.N :]:
            raise ValueError("Changed numerical histories")


def evaluate(xs, numeric, rows, gates):
    return {key: costs(xs, values, numeric, gates[key]) for key, values in rows.items()}


def checked(check=False, file=None):
    data = c.load(file or (TEST if check else FIT), cfg(check))
    wide = u.plans()[u.UNION]
    xs = split(check)
    numeric = a.inputs()[-a.N :] if check else a.inputs()[: a.N]
    observed = {int(k): v for k, v in data["raw"].items()}
    if len(observed) != len(data["raw"]):
        raise ValueError("Repeated placement")
    for rows in observed.values():
        m.validate(rows, a.N)
    if check:
        plans, _, old = checked()
        keys = {0, a.mask(wide), *(a.mask(layers) for layers in plans.values())}
        if set(observed) != keys or data["repeat"] != {str(k): old[k] for k in keys}:
            raise ValueError("Changed fitting sweep")
        special = a.mask(plans[GUARD])
        _, check_trials = a.checked(a.TEST)
        _, fit_trials = a.checked(a.FIT)
        gates = {k: v[-a.N :] for k, v in check_trials.items()}
        for j, key in enumerate(("gate_fit", "gate_check")):
            extra = data[key]
            if set(extra) != {str(k) for k in (0, a.mask(wide), special)}:
                raise ValueError("Missing guard control")
            for k, rows in extra.items():
                m.validate(rows, a.N)
                if not j and rows != fit_trials[int(k)]:
                    raise ValueError("Crossing fit changed")
                if j and gates.setdefault(int(k), rows) != rows:
                    raise ValueError("Crossing check changed")
    else:
        plans, gates = a.checked(a.FIT)
        if set(observed) != set(gates):
            raise ValueError("Unmatched sweep")
    verify_prior(observed, wide, check)
    profiles = evaluate(xs, numeric, observed, gates)
    if not check:
        plans = {**plans, GUARD: choose(wide, profiles)}
    if data["plans"] != plans:
        raise ValueError("Selection changed")
    return plans, profiles, observed


def run(check):
    dst = TEST if check else FIT
    if dst.exists():
        return checked(check)
    ROOT.mkdir(parents=True, exist_ok=True)
    spec = cfg(check)
    wide = u.plans()[u.UNION]
    ref = a.mask(wide)
    files = u.s.verify(u.s.WIDE)
    pilots, gates = a.checked(a.FIT)
    xs = split(False)
    numeric = a.inputs()

    def measure(inputs, keys, label):
        result = m.measure(
            files, inputs, [0, ref, *keys, ref, 0], "safeguard-" + label, True
        )
        return {str(k): v for k, v in result.items()}

    if check:
        plans = checked()[0]
        keys = sorted({a.mask(x) for x in plans.values()}, reverse=True)
        guard = a.mask(plans[GUARD])
        data = {
            "plans": plans,
            "repeat": measure(xs, keys, "repeat"),
            "raw": measure(split(True), keys, "check"),
            "gate_fit": measure(numeric[: a.N], [guard], "axis-repeat"),
            "gate_check": measure(numeric[a.N :], [guard], "axis-check"),
        }
    else:
        keys = list(a.exchanges(wide))
        raw = {}
        for i, part in enumerate((keys[:30], keys[30:])):
            result = measure(xs, part, f"fit-{i}")
            for k, rows in result.items():
                if raw.setdefault(k, rows) != rows:
                    raise ValueError("Baseline drift")
            print("Verified block", i + 1, flush=True)
        profiles = evaluate(
            xs, numeric[: a.N], {int(k): v for k, v in raw.items()}, gates
        )
        data = {"plans": {**pilots, GUARD: choose(wide, profiles)}, "raw": raw}
    u.s.verify(u.s.WIDE)
    c.save(dst, spec, data, lambda file: checked(check, file))
    print("Verified", dst.stem, data["plans"], flush=True)


def jobs():
    from campaign import Work

    cmd = (*m.rank.g.c.d.job().command[:-2], "dense_axis_guard.py")
    yield Work("axis-guard-fit", FIT, (*cmd, "fit"), (a.FIT, d.FIT, n.FIT, joint.TEST))
    yield Work(
        "axis-guard-check", TEST, (*cmd, "check"), (FIT, a.TEST, d.CHECK, n.TEST)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run({"fit": False, "check": True}[sys.argv[1]])
