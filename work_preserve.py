"""Reconstruct the useful tool update while suppressing its action on calculations."""

import math
from statistics import mean

import card_order_fit as f
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

PARENT = f.PRIMARY[0]
FILES = f.PROTECTED
DONE = f.PROTECT_RECEIPT
RIDGE = 0.02
s, p = f.s, f.p


def examples():
    batches = s.lessons.lessons()
    fit = [item for batch, _ in batches for item in batch[::2]]
    probe = [
        item
        for flag in (False, True)
        for pair in s.lessons.probe(flag)
        for item in pair
    ]
    tools = [z for batch in f.training() for z in batch]
    if (len(fit), len(probe), len(tools)) != (256, 64, 192) or len(
        {v[0] for v in fit + probe}
    ) != 320:
        raise ValueError("Unexpected training overlap")
    return fit, probe, tools


def config():
    parent = f.info(PARENT)
    return {
        "version": 1,
        "input": digest(examples()),
        "model": f.l.config()["model"],
        "parent": parent["sha256"],
        "bytes": parent["bytes"],
        "ridge": RIDGE,
        "end": s.END[0],
        "arms": list(FILES),
    }


def points(program):
    rows = []
    for prefix, work, _ in program:
        if len(work) < 3 or s.END[0] in work:
            raise ValueError("Missing open work")
        for i in (0, len(work) // 3, 2 * len(work) // 3, len(work)):
            rows.append((prefix + work[:i], [work[i] if i < len(work) else s.END[0]]))
    return rows


def encode(tok):
    train, probe, actions = examples()
    fit = s.lessons.encode(tok, train)
    selected = [v for i, v in enumerate(fit) if i % 4 == (i // 4) % 4]
    protected = [x for x, _ in points(selected)]
    starts = [x for x, _, _ in fit]
    tools = []
    for item in actions:
        prefix, target = s.n.transfer.encode(tok, item)
        if len(target) < 2:
            raise ValueError("Missing action argument")
        tools.extend([prefix, prefix + target[:1]])
    return starts, protected, tools, points(s.lessons.encode(tok, probe))


def solve(a, tools, plain, keep):
    import torch

    if (
        tools.ndim != 2
        or plain.ndim != 2
        or a.ndim != 2
        or tools.shape[1] != plain.shape[1]
        or a.shape[1] != tools.shape[1]
        or not len(tools)
        or not len(plain)
    ):
        raise ValueError("Bad capture")
    x = torch.cat((tools, plain)).float()
    lengths = x.norm(dim=1, keepdim=True)
    if lengths.min() <= 0 or not torch.isfinite(lengths).all():
        raise ValueError("Invalid activation")
    z = x / lengths
    target = z @ a.float().T
    if not keep:
        target[len(tools) :] = 0
    gram = z @ z.T
    gram.diagonal().add_(RIDGE)
    result = (torch.cholesky_solve(target, torch.linalg.cholesky(gram)).T @ z).to(a)
    if not torch.isfinite(result).all():
        raise ValueError("Invalid fit")
    return result


def response(x, a, output):
    return (x.float() @ a.float().T) @ output.float().T


def repair(k, source, tools, starts, work):
    pairs = []
    scores = []
    for i, (a, b) in enumerate(source):
        keep = k.endswith("-replay")
        plain = starts[i] if k.endswith("-start") else work[i]
        adapted = solve(a, tools[i], plain, keep)
        pairs.append((adapted, b))

        def difference(x, target, old=a, new=adapted, out=b):
            ref = response(x, old, out)
            return float(
                (response(x, new, out) - target * ref).norm()
                / ref.norm().clamp_min(1e-8)
            )

        scores.append(
            [
                difference(tools[i], 1),
                difference(work[i], 0),
                float(adapted.float().norm() / a.float().norm()),
            ]
        )
    return pairs, list(map(mean, zip(*scores, strict=True)))


def probe_logits(engine, probe):
    import torch

    rows = []
    end = s.END[0]
    for start in range(0, len(probe), 16):
        batch = s.n.transfer.batch(
            probe[start : start + 16], engine.tok.pad_token_id, "cuda"
        )
        logits, y = s.n.forward(engine, batch)
        other = logits.gather(1, y[:, None]).squeeze(1)
        rows.append(
            torch.stack(
                (logits[:, end] - other, (logits.argmax(1) == end).float()), dim=1
            )
        )
    return torch.cat(rows).view(-1, 4, 2)


def summary(scores):
    if tuple(scores.shape) != (64, 4, 2):
        raise ValueError("Probe shape changed")
    return {
        "closed": [int(x) for x in scores[:, :, 1].sum(0).tolist()],
        "margin": scores[:, :3, 0].mean(0).tolist(),
    }


def run():
    import torch

    cfg = config()
    DONE.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), s.card_focus.deployed(f.l.RECIPIENT) as (engine, g):
        if checksum(f.l.MODEL) != cfg["model"]:
            raise ValueError("Different intact model")
        source = f.l.bridge.load_adapter(g, f.path(PARENT), cfg["parent"], f.l.WIDTH)
        starts, work, tools, probe = encode(engine.tok)
        layers = list(range(len(source)))
        original = probe_logits(engine, probe)
        print("Capturing calculations", flush=True)
        first = p.capture(engine, starts, layers)
        inside = p.capture(engine, work, layers)
        with s.d.install(engine, source):
            parent = probe_logits(engine, probe)
            action = p.capture(engine, tools, layers)
        data = {"original": summary(original), "source": summary(parent), "edits": {}}
        for k in FILES:
            pairs, errors = repair(k, source, action, first, inside)
            with s.d.install(engine, pairs):
                test = probe_logits(engine, probe)
            fresh = s.d.export(g, f.path(k), pairs)
            if any(
                not torch.equal(y, v) or torch.equal(x, u)
                for (x, y), (u, v) in zip(source, fresh, strict=True)
            ):
                raise ValueError("Changed factors")
            with s.d.install(engine, fresh):
                if not torch.equal(test, probe_logits(engine, probe)):
                    raise ValueError("Reload changed decisions")
            if not torch.equal(original, probe_logits(engine, probe)):
                raise ValueError("Failed rollback")
            data["edits"][k] = {
                "sha256": checksum(f.path(k)),
                "bytes": f.path(k).stat().st_size,
                "errors": errors,
                "probe": summary(test),
            }
            print(k, errors, summary(test), flush=True)
        with s.d.install(engine, source):
            if not torch.equal(parent, probe_logits(engine, probe)):
                raise ValueError("Teacher adapter changed")
    if cfg != config():
        raise ValueError("Fit source changed")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


def validate(cfg, data):
    edits = data["edits"]
    if set(edits) != set(FILES) or len({v["sha256"] for v in edits.values()}) != len(
        FILES
    ):
        raise ValueError("Incomplete controls")
    for k, v in edits.items():
        if (
            v["sha256"] != checksum(f.path(k))
            or v["bytes"] != f.path(k).stat().st_size
            or v["bytes"] != cfg["bytes"]
            or len(v["errors"]) != 3
            or not all(0 <= x < 1e4 for x in v["errors"])
        ):
            raise ValueError("Invalid export")
    for item in (
        data["original"],
        data["source"],
        *[v["probe"] for v in edits.values()],
    ):
        if (
            len(item["closed"]) != 4
            or not all(0 <= x <= 64 for x in item["closed"])
            or len(item["margin"]) != 3
            or not all(map(math.isfinite, item["margin"]))
        ):
            raise ValueError("Invalid calculation check")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed calibration")
    validate(doc["config"], doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "protect-calculations",
        DONE,
        ("./torch-run", "work_preserve.py"),
        (f.marker("intact"),),
    )


def report():
    if not DONE.exists():
        return []
    data = checked()
    lines = [
        "### Can the tool update leave calculations alone?",
        "",
        "We [refitted the input factors](ACTIVATIONS.md#can-a-tool-adapter-leave-the-models-own-calculations-alone) to reproduce the tool update and protect either intermediate calculation positions or just prompt endings. Replay tries to preserve the update in both settings. Tool error gives the relative change in adapter output on its own training states. Work gives the relative size of the remaining output on fixed calculation states. Norm compares input-factor lengths. Ratios average across layers.",
        "",
        "The closing counts use 64 separate calculations at the beginning, after one and two thirds of the supplied work and after all of it. Each gap is the mean log odds of closing versus the next reference token at the three unfinished positions. A valid continuation can differ from the supplied one. The autonomous runs use no supplied work.",
        "",
        "| File | Tool error | Work | Norm | Close at start | One third | Two thirds | End | Gap at start | One third | Two thirds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def entry(label, v, stats=("–",) * 3):
        return row(label, *stats, *v["closed"], *(f"{x:+.2f}" for x in v["margin"]))

    lines.extend(
        [
            entry("Intact", data["original"]),
            entry("Intact, both orders", data["source"]),
        ]
    )
    for k, v in data["edits"].items():
        lines.append(entry(FILES[k], v["probe"], [f"{x:.3f}" for x in v["errors"]]))
    return [*lines, ""]


def stopping_changes(base, edited):
    """Return matched changes across the same 224 unassisted questions."""
    from statistics import median

    def rows(doc):
        labels = [(n, tag) for _, batch in doc["calls"] for n, tag in batch][
            : len(doc["rows"])
        ]
        result = []
        for r, (length, tag) in zip(doc["rows"], labels, strict=True):
            if length != r["length"] or tag not in ("closed", "early", "limit"):
                raise ValueError("Incorrect stop accounting")
            result.append((r["uid"], r["correct"], length, tag))
        return result

    groups = {
        k: [] for k in ((True, True), (True, False), (False, True), (False, False))
    }
    for x, y in zip(rows(base), rows(edited), strict=True):
        if x[0] != y[0]:
            raise ValueError("Mismatched reasoning tasks")
        groups[x[1], y[1]].append((x, y))
    return [
        (
            len(group),
            sum(y[2] < x[2] for x, y in group),
            *(
                f"{median(v[i][2] for v in group):g}" if group else "–"
                for i in range(2)
            ),
            sum(x[3] == y[3] == "closed" for x, y in group),
            sum(x[3] == "limit" and y[3] == "closed" for x, y in group),
        )
        for group in groups.values()
    ]


def repair_counts(base, parent, edited, teacher):
    missed = base - parent
    restored = edited & missed
    return (
        len(missed),
        len(restored),
        len(restored & teacher),
        len(edited - parent - base),
        len(parent - edited),
        len((parent - edited) & teacher),
        len(edited),
    )


def reasoning(stats):
    import layer_reserve as z

    if PARENT not in stats:
        return []
    lines = [
        "### Did the tool update end reasoning too soon?",
        "",
        "We paired individual answers from the intact base with each update on the same 224 questions. Shorter counts decreases in generated tokens. Both closed means both students emitted their own closing marker. Limit to closed means that only the base needed the deadline controller to end its work. These comparisons describe the answers after the fact. They cannot establish that extra time would have recovered a lost answer.",
        "",
        "| File | Outcome | Questions | Shorter | Base median | Edited median | Both closed | Limit to closed |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    base = read(z.marker(z.t.INTACT))
    for k in (*f.arms("intact"), f.r.LIFT, *FILES, *f.DELTA, *f.ORIENT):
        if k in f.ORIENT and f.family(k) != "intact":
            continue
        if k in stats:
            groups = stopping_changes(base, read(z.marker(k)))
            if sum(v[0] for v in groups) != 224:
                raise ValueError("Missing question")
            for label, values in zip(
                ("Kept", "Lost", "Gained", "Neither"), groups, strict=True
            ):
                lines.append(row(z.FILES[k], label, *values))
    repairs = [k for k in (*FILES, *f.DELTA, *f.ORIENT, *f.LOCAL) if k in stats]
    if repairs:
        lines += [
            "",
            "### Did the repair recover the same reasoning problems the tool update lost?",
            "",
            "Compare each repair to its own tool adapter trained on both card orders at selected layers. The locally fitted rows use the adapter trained at reduced width. The transferred rows use the wide adapter after removing the same channels. Missed counts wins of the unadapted base at that width lost to its adapter. Restored counts those exact wins regained. New counts wins absent from both. Dropped counts successes of the original adapter lost after repair. The teacher columns count the corresponding subset also solved by the 120B model.",
            "",
            "| File | Test | Missed | Restored | Teacher among restored | New | Dropped | Teacher among dropped | Total |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k in repairs:
            base_key, parent_key = (
                (z.t.INTACT, PARENT)
                if f.family(k) == "intact"
                else (z.t.BASE, "order-cut-mapped" if k in f.LOCAL else "return-mapped")
            )
            if parent_key not in stats:
                continue
            for n, label in enumerate(("Pairs /112", "Games /24")):
                counts = repair_counts(
                    stats[base_key][n],
                    stats[parent_key][n],
                    stats[k][n],
                    stats["teacher"][n],
                )
                lines.append(row(z.FILES[k], label, *counts))
    return [*lines, ""]


if __name__ == "__main__":
    run()
