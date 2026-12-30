"""Isolate changes in voluntary closure by block, direction and token position."""

import math
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean

import dense_partial_fit as z
import dense_system as s
from binding_portable import checksum
from skills_probe import digest
from width_study import read

q = z.q
SITES = tuple(z.r.anchor.SITES)
ROOT = z.ROOT / "finish-site"
PLAN, DONE = (ROOT / p for p in ("choice.json", "held.json"))
BOTH, LAST, PAST = MODES = ("all", "final", "history")
FILES = (z.START, z.SELF)
CLOSE = 35
BATCH = 16
FIT_GROUPS = (0, 5, 10, 15)


def panels(ids):
    if len(ids) != 768:
        raise ValueError("Incomplete histories")
    fit = [
        ids[stage * 128 + 8 * i + j]
        for stage in range(4)
        for i in FIT_GROUPS
        for j in range(8)
    ]
    for panel, n in ((fit, 32), (ids[512:], 64)):
        for j in range(n):
            a, b, c = (panel[j + k * n] for k in range(3))
            if not (len(a) < len(b) < len(c) and a == b[: len(a)] and b == c[: len(b)]):
                raise ValueError("Unmatched histories")
    return fit, ids[512:]


def config():
    return {
        "source": [
            checksum(Path(m.__file__))
            for m in (z, z.base, z.r, q, q.fit, q.fit.down_lora, q.m, q.m.base)
        ],
        "driver": checksum(Path(__file__)),
        "fits": read(z.READY)["digest"],
        "panels": digest(panels(s.c.d.inputs())),
        "sites": list(SITES),
    }


def strength(a, b):
    """Frobenius norm of 2(B2 A2 - B1 A1) via small Gram matrices."""
    import torch

    left = torch.cat((b[1], -a[1]), dim=1).double()
    right = torch.cat((b[0], a[0])).double()
    return 2 * ((left.T @ left) * (right @ right.T)).sum().sqrt().item()


def replace_at(original, donor, index):
    if not 0 <= index < len(original) == len(donor):
        raise ValueError("Invalid block")
    return [donor[j] if j == index else item for j, item in enumerate(original)]


def apply_at(base, own, other, pos, mode):
    """Both contributions are computed on identical incoming MLP activations."""
    if mode == BOTH:
        return base + other
    if mode not in (LAST, PAST):
        raise ValueError("Invalid intervention")
    default, edit = (own, other) if mode == LAST else (other, own)
    out = base + default
    out[pos] = (base + edit)[pos]
    return out


def outputs(logits):
    import torch

    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite predictions")
    top = logits.argmax(dim=1)
    selected = logits[:, CLOSE].clone()
    logits[:, CLOSE] = -torch.inf
    odds = selected - torch.logsumexp(logits, dim=1)
    return list(map(list, zip(odds.tolist(), top.tolist(), strict=True)))


def score(engine, weights, batches, partial=None):
    def patch(module, args, out):
        own, other = (
            q.fit.down_lora.adapter(args[0], *pair) for pair in (weights[index], donor)
        )
        return apply_at(out, own, other, tuple(batch[1][:2]), mode)

    result = []
    with ExitStack() as stack:
        if partial is None:
            stack.enter_context(q.fit.attach(engine, SITES, weights))
        else:
            index, donor, mode = partial
            layer = q.core.layers_of(engine)[SITES[index]]
            stack.enter_context(
                q.fit.attach(
                    engine,
                    SITES[:index] + SITES[index + 1 :],
                    weights[:index] + weights[index + 1 :],
                )
            )
            stack.enter_context(layer.mlp.down_proj.register_forward_hook(patch))
        for batch in batches:
            result.extend(outputs(q.forward(engine, batch)))
    return result


def compare(parent, treatment):
    """Each direction uses its own parent. Positive values favor closure."""
    if len(parent) != len(treatment) or len(parent) not in (128, 256):
        raise ValueError("Wrong panel")
    n = len(parent) // 4
    result = []
    for j in range(0, len(parent), n):
        base, test = parent[j : j + n], treatment[j : j + n]
        diff = [b[0] - a[0] for a, b in zip(base, test, strict=True)]
        result.append(
            [
                fmean(diff),
                sum(x > 0 for x in diff),
                sum(a[1] == CLOSE for a in base),
                sum(a[1] == CLOSE for a in test),
                sum(a[1] != b[1] for a, b in zip(base, test, strict=True)),
            ]
        )
    return result


def effect(rows):
    a, b = rows
    return [(x[0] - y[0]) / 2 for x, y in zip(a, b, strict=True)]


def average(rows):
    return fmean(effect(rows)[:3])


def choose(records):
    if [r["site"] for r in records] != list(SITES):
        raise ValueError("Wrong blocks")
    first = max(records, key=lambda r: average(r["rows"]))
    control = min(
        (r for r in records if r != first), key=lambda r: abs(r["norm"] - first["norm"])
    )
    return [first["site"], control["site"]]


def file(site, recipient):
    return ROOT / f"{recipient}-{site}.gguf"


def validate(rows, n):
    if len(rows) != 2 or any(len(part) != 4 for part in rows):
        raise ValueError("Missing stage or direction")
    for part in rows:
        for item in part:
            if (
                len(item) != 5
                or not math.isfinite(item[0])
                or any(type(x) is not int or not 0 <= x <= n for x in item[1:])
                or abs(item[2] - item[3]) > item[4]
            ):
                raise ValueError("Invalid closure data")


def planned(path=PLAN):
    data = s.c.load(path, config())
    for r in data["fit"]:
        if not 0 < r["norm"] < math.inf:
            raise ValueError("Invalid change")
        validate(r["rows"], 32)
    if data["choice"] != choose(data["fit"]):
        raise ValueError("Choice changed")
    return data


def held_config():
    return {**config(), "plan": read(PLAN)["digest"]}


def checked(path=DONE):
    plan = planned()
    data = s.c.load(path, held_config())
    if [item["site"] for item in data] != plan["choice"]:
        raise ValueError("Wrong replication")
    for item in data:
        for mode in MODES:
            validate(item[mode], 64)
        for name in FILES:
            stored = file(item["site"], name)
            if (
                stored.stat().st_size != z.adapter(name).stat().st_size
                or checksum(stored) != item["weights"][name]
            ):
                raise ValueError("Weight edit changed")
    return data


def batches(engine, ids):
    return [
        q.pack(engine, [(x, [2]) for x in ids[j : j + BATCH]])
        for j in range(0, len(ids), BATCH)
    ]


def replay(original, current):
    if original != current:
        raise ValueError("Replay mismatch")


def fit(engine, weights, ids):
    cfg = config()
    data = batches(engine, ids)

    def run(params):
        return score(engine, params, data)

    base = [run(p) for p in weights]
    records = []
    for i, site in enumerate(SITES):
        rows = []
        for j, recipient in enumerate(weights):
            params = replace_at(recipient, weights[1 - j], i)
            rows.append(compare(base[j], run(params)))
        records.append(
            {"site": site, "norm": strength(weights[0][i], weights[1][i]), "rows": rows}
        )
        print("Fitting block", site, flush=True)
    replay(base, [run(p) for p in weights])
    choice = choose(records)
    s.c.save(PLAN, cfg, {"fit": records, "choice": choice}, planned)
    print("Fixed candidate and control", *choice, flush=True)


def replication(gg, engine, weights, ids):
    import torch

    choice = planned()["choice"]
    cfg = held_config()
    data = batches(engine, ids)

    def run(params):
        return score(engine, params, data)

    base = [run(p) for p in weights]
    records = []
    for site in choice:
        i = SITES.index(site)
        item = {"site": site, "weights": {}, **{mode: [] for mode in MODES}}
        for j, recipient in enumerate(weights):
            donor = weights[1 - j]
            edited = replace_at(recipient, donor, i)
            expected = run(edited)
            dest = file(site, FILES[j])
            restored = q.fit.down_lora.export(gg, dest, edited, layers=SITES, alpha=8)
            if not all(
                torch.equal(a, b)
                for x, y in zip(edited, restored, strict=True)
                for a, b in zip(x, y, strict=True)
            ):
                raise ValueError("Factor mismatch")
            replay(expected, run(restored))
            item["weights"][FILES[j]] = checksum(dest)
            for mode in MODES:
                actual = score(engine, recipient, data, (i, donor[i], mode))
                if mode == BOTH:
                    replay(expected, actual)
                item[mode].append(compare(base[j], actual))
            print("Verified block", site, FILES[j], flush=True)
        records.append(item)
    replay(base, [run(p) for p in weights])
    return cfg, records


def run():
    import torch

    if DONE.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    z.fitted()
    gg, engine, prior = z.load()
    changed = z.r.factors(
        gg, z.adapter(z.SELF), {"widths": [z.t.b.t.a.sizes(z.t.K)] * 26}
    )
    before = q.m.base.fingerprint(engine.model)
    a, b = panels(s.c.d.inputs())
    with torch.no_grad():
        if not PLAN.exists():
            fit(engine, (prior, changed), a)
        cfg, records = replication(gg, engine, (prior, changed), b)
    if q.m.base.fingerprint(engine.model) != before:
        raise ValueError("Changed base")
    s.c.save(DONE, cfg, records, checked)


def job():
    from campaign import Work

    return Work(
        "finish-site",
        DONE,
        ("./torch-run", "dense_finish_site.py"),
        (z.READY, s.c.d.FIT),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
