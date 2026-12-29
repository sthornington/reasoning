"""Protect downstream calls while keeping the first card edit at the same file size."""

import math
from contextlib import ExitStack

import card_order_fit as lessons
import rule_narrow_card as c
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

narrow, anchor, m, fit = c.narrow, c.anchor, c.m, c.fit
PARENT = c.ARMS[0]
SHIELD = c.PARENT
ARMS = ("keep-turns", "keep-permuted")
ROOT = c.ROOT / "turns"
DONE = ROOT / "fit.json"
SEED = 642031
SITES = (16, 17, 20, 25)
KINDS = (
    *c.KINDS,
    "found",
    "found-other",
    "enough",
    "measured",
    "corrected",
    "both",
    "replaced",
)
LABELS = (
    "Needed",
    "Given",
    "Other",
    "Mismatch",
    "Relevant",
    "Read",
    "Card",
    "Card plus unrelated",
    "Card plus relevant",
    "Web",
    "Web corrects",
    "Both",
    "Both correct",
)
STEPS = ((0, 0, 1), (2, 0, 1), (4, 0, 2), (1, 1, 2), (3, 1, 2), (6, 1, 2), (7, 1, 2))


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown turn protection")
    return ROOT / (name + ".gguf")


def job():
    from campaign import Work

    return Work(
        "rule-keep-turns",
        DONE,
        ("./torch-run", "rule_keep_turns.py"),
        (narrow.DONE, c.DONE),
    )


def material():
    e = lessons.e
    cat = read(e.SNAPSHOT)
    verified = {x[3]: x[0] for x in lessons.lessons()}
    splits = c.material()
    for groups in splits:
        for group in groups:
            actions = tuple(group[j]["gold"] for j in (0, 1, 5))
            q = verified[actions]
            for src, command, target in STEPS:
                example = group[src]
                kind, key = (("facts", q["name"]), ("web", q["month"]))[command]
                lines = example["user"].splitlines()
                n = 1 if src < 6 else 0
                if (
                    example["gold"] != actions[command]
                    or lines.pop() != f"Lookups remaining: {n + 1}. Next action?"
                ):
                    raise ValueError("Unverified tool history")
                lines.extend(
                    (
                        "Action " + actions[command],
                        e.source_text(cat, kind, key),
                        f"Lookups remaining: {n}. Next action?",
                    )
                )
                group.append(
                    {**example, "user": "\n".join(lines), "gold": actions[target]}
                )
    return splits


def encode(tok, groups):
    panels = []
    seen = set()
    for split in groups:
        pairs = []
        for g in split:
            for kind, rec in zip(KINDS, g, strict=True):
                p, y = m.nt.transfer.encode(tok, rec)
                if tuple(p) in seen or p[-4:] != [34, 35, 6566, 1058] or y[-1] != 2:
                    raise ValueError("Repeated or malformed follow-up")
                seen.add(tuple(p))
                pairs.append((kind, p, y))
        panels.append(pairs)
    if list(map(len, panels)) != [312, 624]:
        raise ValueError("Changed groups")
    return panels


def config():
    data = c.checked()
    if [x["site"] for x in data["sites"] if x["check"]] != list(SITES):
        raise ValueError("Unexpected causal sites")
    return {
        "version": 1,
        "parent": data["files"][PARENT]["sha256"],
        "source": c.config(),
        "material": digest(material()),
        "sites": list(SITES),
        "seed": SEED,
    }


def protect(features, q, base, parent, site, stride=None):
    """Minimum norm solution with fixed openings and a protected native subspace."""
    import torch

    stride = len(KINDS) if stride is None else stride
    a, b = base
    new, out = parent
    r = a.shape[0] // 2
    if not (
        torch.equal(a[:r], new[:r])
        and torch.equal(b, out)
        and len(features) % stride == 0
    ):
        raise ValueError("Different parent or examples")
    w = new[r:].double()
    delta = w - a[r:].double()
    b2 = b[:, r:].double()
    q = q.double()
    z = features.double()
    keep = torch.arange(len(z), device=z.device) % stride == 0
    if not torch.all(z.norm(dim=1) > 0) or not (delta.norm() > 0):
        raise ValueError("Missing signal")

    def size(x):
        return (2 * ((b2.T @ b2) * (x @ x.T)).sum().sqrt()).item()

    def solve(x):
        x = x / x.norm(dim=1, keepdim=True)
        target = -(x @ delta.T)
        target[keep] = 0
        design = anchor.project(x, q)
        y = torch.linalg.solve(design @ design.T, target)
        dx = y.T @ design
        mismatch = (design @ dx.T - target).norm() / target.norm()
        if not (mismatch < 1e-5 and torch.isfinite(dx).all()):
            raise ValueError("Unstable constraints")
        return dx

    results = {}
    diagnostics = []
    norm = None
    for key in ARMS:
        x = z.clone()
        if norm is not None:
            order = torch.randperm(
                x.shape[1], generator=torch.Generator().manual_seed(SEED + site)
            )
            x[~keep] = z[~keep][:, order.to(x.device)]
        step = solve(x)
        if norm is not None:
            step = step * (norm / size(step))
        edited = (w + step).to(new)
        actual = edited.double() - w
        strength = size(actual)
        if norm is None:
            norm = strength
        leak = (actual @ q).norm() / actual.norm()
        if not (
            math.isfinite(strength)
            and strength > 0
            and abs(strength / norm - 1) < 0.01
            and leak < 0.03
        ):
            raise ValueError(
                f"Unmatched changes or lost projection {strength} {norm} {leak}"
            )

        def effect(mask, mat):
            return float(
                ((z[mask] @ mat.T) @ b2.T).norm() / ((z[mask] @ delta.T) @ b2.T).norm()
            )

        stats = [
            strength,
            float(leak),
            effect(keep, actual),
            effect(~keep, actual + delta),
        ]
        diagnostics.append(stats)
        results[key] = (torch.cat((new[:r], edited)), out)
    return results, diagnostics


def batches(engine, rows, device="cuda"):
    # Keep one complete group per batch for all conditions.
    n = len(KINDS)
    result = []
    for j in range(0, len(rows), n):
        g = rows[j : j + n]
        if tuple(x[0] for x in g) != KINDS:
            raise ValueError("Unpaired positions")
        batch = m.nt.transfer.batch(
            [(p, y) for _, p, y in g], engine.tok.pad_token_id, device
        )
        result.append((g, batch))
    return result


def forward(engine, sets, weights, replace=None, record=False):
    import torch

    results = []
    features = {i: [] for i in SITES}
    layers = m.base.core.layers_of(engine)
    adapter = fit.down_lora.adapter
    for group, batch in sets:
        ids = torch.arange(len(group), device=batch[0].device)
        pos = torch.tensor([len(p) - 1 for _, p, _ in group], device=batch[0].device)

        def attach(i, ids=ids, pos=pos):
            def hook(module, args, out):
                x = args[0]
                change = adapter(x, *weights[i])
                if i in SITES:
                    if record:
                        features[i].append(x[ids, pos])
                    if replace is not None:
                        change[ids, pos] = adapter(x, *replace[i])[ids, pos]
                return out + change

            return hook

        with ExitStack() as stack:
            for i, layer in enumerate(layers):
                stack.enter_context(
                    layer.mlp.down_proj.register_forward_hook(attach(i))
                )
            top, loss = c.rank.predictions(engine, batch)
        start = 0
        for kind, _, target in group:
            end = start + len(target)
            results.append(
                (
                    kind,
                    top[start],
                    top[start] == target[0],
                    top[start:end] == target,
                    sum(loss[start:end]) / len(target),
                )
            )
            start = end
        if start != len(top):
            raise ValueError("Unexpected responses")
    return results, {i: torch.cat(v) for i, v in features.items()} if record else None


def compare(original, current):
    if len(original) != len(current) or not original or len(original) % len(KINDS):
        raise ValueError("Incomplete trajectories")
    output = []
    for i, k in enumerate(KINDS):
        pairs = list(
            zip(original[i :: len(KINDS)], current[i :: len(KINDS)], strict=True)
        )
        if any(x[0] != k or y[0] != k for x, y in pairs):
            raise ValueError("Unmatched trajectory")
        output.append(
            [
                len(pairs),
                sum(x[1] != y[1] for x, y in pairs),
                sum(y[2] for x, y in pairs),
                sum(y[3] for x, y in pairs),
                sum(y[3] and not x[3] for x, y in pairs),
                sum(x[3] and not y[3] for x, y in pairs),
                sum(y[4] for x, y in pairs) / len(pairs),
            ]
        )
    return output


def study(engine, gg, panels):
    import torch

    shield = c.parent(gg)
    current = c.parent(gg, c.path(PARENT))
    for i, ((a, b), (x, y)) in enumerate(zip(shield, current, strict=True)):
        if not torch.equal(b, y) or (not torch.equal(a, x)) != (i in SITES):
            raise ValueError("Unexpected edits")
    train, check = [batches(engine, g) for g in panels]
    native = narrow.data()[:2]
    cohorts = [m.nt.transfer.batch(g, engine.tok.pad_token_id, "cuda") for g in native]
    initial = c.rank.predictions(engine, train[0][1])
    with fit.attach(
        engine, c.SITES, [(a[: c.RANK], b[:, : c.RANK]) for a, b in shield]
    ):
        bases, _ = anchor.collect(engine, cohorts[0], native[0], sites=SITES)
    _, features = forward(engine, train, shield, record=True)
    edits = {k: list(current) for k in ARMS}
    diagnostics = []
    for site, q in zip(SITES, bases, strict=True):
        parts, d = protect(features[site], q, shield[site], current[site], site)
        for k in ARMS:
            edits[k][site] = parts[k]
        diagnostics.append([site, *d])
        print("Protected", site, d, flush=True)
    reference = forward(engine, check, shield)[0]
    original = forward(engine, check, current)[0]
    reverted = forward(engine, check, current, replace=shield)[0]
    if original != forward(engine, check, current)[0]:
        raise ValueError("Intervention did not revert")
    tests = {
        k: compare(reference, v)
        for k, v in ((SHIELD, reference), (PARENT, original), ("last", reverted))
    }
    with fit.attach(engine, c.SITES, current):
        parent_checks = anchor.observe(engine, cohorts)
    files = {}
    for name, values in edits.items():
        prior = forward(engine, check, values)[0]
        with fit.attach(engine, c.SITES, values):
            observed = anchor.observe(engine, cohorts)
        out = path(name)
        saved = fit.down_lora.export(gg, out, values, layers=c.SITES, alpha=4 * c.RANK)
        repeat = forward(engine, check, saved)[0]
        with fit.attach(engine, c.SITES, saved):
            if observed != anchor.observe(engine, cohorts) or prior != repeat:
                raise ValueError("Changed after reload")
        files[name] = {
            "bytes": out.stat().st_size,
            "sha256": checksum(out),
            "native": anchor.comparison(parent_checks, observed),
        }
        tests[name] = compare(reference, repeat)
        print("Verified", name, tests[name][0][:6], tests[name][8][:6], flush=True)
    if initial != c.rank.predictions(engine, train[0][1]):
        raise ValueError("Adapter removal changed predictions")
    return {"sites": diagnostics, "files": files, "tests": tests}


def validate(data, budget):
    if [s[0] for s in data["sites"]] != list(SITES):
        raise ValueError("Wrong layers")
    for _, real, other in data["sites"]:
        for strength, leak, opening, remaining in (real, other):
            if not (
                0 < strength < math.inf
                and 0 <= leak < 0.03
                and 0 <= opening < math.inf
                and 0 <= remaining < math.inf
                and abs(strength / real[0] - 1) < 0.01
            ):
                raise ValueError("Invalid correction")
    files = data["files"]
    if set(files) != set(ARMS) or len({v["sha256"] for v in files.values()}) != len(
        ARMS
    ):
        raise ValueError("Missing control")
    for rec in files.values():
        if (
            rec["bytes"] != budget
            or len(rec["native"]) != 8
            or any(
                not (0 <= changed <= n and 0 <= a < math.inf and 0 <= b < math.inf)
                for n, changed, a, b in rec["native"]
            )
        ):
            raise ValueError("Wrong budget or native prediction count")
    tests = data["tests"]
    if set(tests) != {SHIELD, PARENT, "last", *ARMS}:
        raise ValueError("Missing tests")
    for name, rows in tests.items():
        for i, (_, r) in enumerate(zip(KINDS, rows, strict=True)):
            n, changed, start, full, added, lost, loss = r
            base = tests[SHIELD][i][3]
            if not (
                n == 48
                and 0 <= changed <= n
                and 0 <= full <= start <= n
                and 0 <= added <= n - base
                and 0 <= lost <= base
                and base + added - lost == full
                and 0 <= loss < math.inf
            ):
                raise ValueError("Invalid comparisons")
            if name == SHIELD and (changed or added or lost):
                raise ValueError("Changed baseline")


def checked(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if config() != doc["config"] or doc["digest"] != digest(data):
        raise ValueError("Changed study")
    validate(data, c.path(PARENT).stat().st_size)
    for k, f in data["files"].items():
        if checksum(path(k)) != f["sha256"] or path(k).stat().st_size != f["bytes"]:
            raise ValueError("Changed deployment")
    return data


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    gg = m.base.tensors.library()
    src, _ = m.layer_trial.file_info(anchor.MODEL)
    book = m.base.decode(gg, src, cfg["source"]["anchors"]["model"])
    cut = narrow.verify_cut(gg, book, narrow.config())
    engine, _ = m.load_deployed(gg, book)
    fingerprint = m.base.fingerprint(engine.model)
    groups = encode(engine.tok, material())
    if (
        digest(groups)
        != "5aae8120c1d38f2ce35a63cb94387d16157000c4427d8f9acd10c41163c3409f"
    ):
        raise ValueError("Changed trajectories")
    with torch.no_grad(), narrow.narrower(engine, cut):
        data = study(engine, gg, groups)
    if (
        fingerprint != m.base.fingerprint(engine.model)
        or cfg != config()
        or checksum(narrow.MODEL) != cfg["source"]["width"]
    ):
        raise ValueError("Baseline changed")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified follow-up comparisons", flush=True)


if __name__ == "__main__":
    run()
