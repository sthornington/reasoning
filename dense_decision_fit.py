"""Fit equal-budget interventions on contrasting tokens or their neighbors."""

import math
import sys
from contextlib import nullcontext
from pathlib import Path

import dense_decision_positions as pos
import dense_scale_export as e
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, q, c, r, p = pos.f, e.q, e.c, e.r, e.p
ROOT = f.ROOT / "decisions"
BARE = "bare"
METHODS = (BARE, pos.EVEN, *pos.EDITS)
STAGES = ("first", "answer", "crossed", "empty")
COUNTS = dict(zip(pos.ORDER, (18, 18, 6, 6, 6, 2), strict=True))


def marker(k):
    return ROOT / f.marker(k).name


def path(k, arm):
    if arm not in pos.EDITS:
        raise ValueError("Unknown sample placement")
    return marker(k).with_name(k + "-" + arm + ".gguf")


def config(k):
    return {
        "fit": read(f.marker(k))["digest"],
        "export": read(e.marker(k))["digest"],
        "positions": checksum(Path(pos.__file__)),
        "code": checksum(Path(__file__)),
        "transfer": checksum(Path(e.__file__)),
        "solver": checksum(Path(f.__file__)),
        "methods": list(METHODS),
        "layout": k,
    }


def slots(kind, group):
    positions = {arm: [] for arm in pos.EDITS}
    offset = 0
    for (_, tokens), locations in zip(group, pos.plans(kind, group), strict=True):
        for arm, selected in positions.items():
            selected.extend(offset + j for j in locations[arm])
        offset += len(tokens)
    return positions


def targets(gg, engine, train):
    """Evaluate the reference once on the union of the two position sets."""
    import torch

    factors = r.factors(gg, c.TOOL, {"widths": [q.m.WIDTH] * f.N})
    result = {arm: [] for arm in pos.EDITS}
    with torch.no_grad():
        for step in train:
            for batches in result.values():
                batches.append({})
            for kind, group in step.items():
                x, choices = q.pack(engine, group)
                indices = slots(kind, group)
                all_ids = sorted(set().union(*indices.values()))
                loc = {j: i for i, j in enumerate(all_ids)}
                with (
                    q.fit.attach(engine, r.anchor.SITES, factors)
                    if kind in r.SLOTS
                    else nullcontext()
                ):
                    logits = q.forward(engine, (x, choices[:, all_ids]))
                    donor = logits.log_softmax(-1).cpu()
                for arm, points in indices.items():
                    batch = x, choices[:, points]
                    score = (
                        donor if points == all_ids else donor[[loc[j] for j in points]]
                    )
                    result[arm][-1][kind] = (batch, score)
    return result


def task(group, event, stage):
    """The label is supplied only for scoring. Exchange work without the answer."""
    name, i, j, delta, left, right = event
    if stage not in STAGES or (name in pos.ORDER[:2] and stage != "first"):
        raise ValueError("Invalid comparison")
    examples = []
    for idx, other, answer in ((i, j, left), (j, i, right)):
        prompt, truth = group[idx]
        position = delta if stage == "first" else answer
        prefix = truth[:position]
        if stage in ("crossed", "empty"):
            sep = truth.index(35)
            work = group[other][1]
            if sep >= position:
                raise ValueError("Wrong answer boundary")
            prefix = (work[: work.index(35)] if stage == "crossed" else []) + prefix[
                sep:
            ]
        examples.append((prompt + prefix, [truth[position]]))
    if (examples[0][1] == examples[1][1]) != (name == "command"):
        raise ValueError("Missing or spurious contrast")
    return examples


def prompts(engine, held):
    result = []
    for step in held:
        for kind, group in step.items():
            events = pos.events(kind, group)
            for stage in STAGES[:1] if kind == "tools" else STAGES:
                items = [x for ev in events for x in task(group, ev, stage)]
                result.append((stage, [ev[0] for ev in events], q.pack(engine, items)))
    return result


def compare(logits, labels):
    import torch

    if len(logits) % 2 or labels.shape != (len(logits),):
        raise ValueError("Expected aligned pairs")
    target = labels.view(-1, 2)
    leading = logits.argmax(-1).view(-1, 2)
    ok = leading.eq(target)
    chosen = logits[
        torch.arange(len(logits), device=labels.device)[:, None],
        target.repeat_interleave(2, dim=0),
    ]
    gap = (chosen[:, 0] - chosen[:, 1]).view(-1, 2)
    return list(zip(ok.sum(1).tolist(), (gap[:, 0] - gap[:, 1]).tolist(), strict=True))


def measure(engine, probes):
    import torch

    rows = {}
    with torch.no_grad():
        for stage, names, batch in probes:
            pairs = compare(q.forward(engine, batch), batch[1][2])
            for name, (hits, delta) in zip(names, pairs, strict=True):
                key = name + " " + stage
                rows.setdefault(key, []).append([hits, delta])
    return rows


def check_scores(rows):
    expected = {
        name + " " + stage: n
        for name, n in COUNTS.items()
        for stage in (STAGES[:1] if name in pos.ORDER[:2] else STAGES)
    }
    if set(rows) != set(expected):
        raise ValueError("Lost paired probes")
    for key, entries in rows.items():
        if len(entries) != expected[key] or any(
            type(n) is not int
            or n not in (0, 1, 2)
            or not math.isfinite(gap)
            or (key.startswith("command ") and gap != 0)
            for n, gap in entries
        ):
            raise ValueError("Invalid held contrasts")


def records(k, file=None):
    data = c.load(file or marker(k), config(k))
    if set(data["scores"]) != set(METHODS) or set(data["files"]) != set(pos.EDITS):
        raise ValueError("Incomplete trial")
    for rows in data["scores"].values():
        check_scores(rows)
    seen = set()
    for arm, info in data["files"].items():
        dest = path(k, arm)
        if (
            dest.stat().st_size != p.SIZE
            or info["sha256"] != checksum(dest)
            or not 0 < info["changed"] <= 549 * f.H
            or len(info["history"]) != f.STEPS
            or not all(
                0 < a < math.inf and 0 < b < math.inf for a, b in info["history"]
            )
        ):
            raise ValueError("Broken fit")
        seen.add(info["sha256"])
    if len(seen) != len(pos.EDITS):
        raise ValueError("Repeated file")
    return data


def main(k):
    import torch

    if marker(k).exists():
        return records(k)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(k)
    original = f.checked(k)
    transfer = e.records(k)
    train, held = f.lessons(True)
    if digest([train, held]) != f.config(k)["pairs"]:
        raise ValueError("Changed calibration")
    pos.coverage(train)
    pos.coverage(held)
    torch.manual_seed(q.m.SEED)
    gg, engine = f.d.load_parent()
    fp = q.m.base.fingerprint(engine.model)
    probes = prompts(engine, held)
    (checks,) = f.prepare(gg, engine, [held])
    lessons = targets(gg, engine, train)
    base = q.m.base.decode(gg, p.paths(k)[0], p.verify(k)["model"])
    even = q.m.base.decode(gg, e.path(k, e.OWN), transfer["files"][e.OWN]["sha256"])
    results = {}
    files = {}
    with torch.no_grad(), r.trade.b.f.apply(engine, even, [], sites=[]):
        if f.evaluate(engine, checks) != original["end"]:
            raise ValueError("Different evenly sampled file")
        results[pos.EVEN] = measure(engine, probes)
    with r.trade.b.f.apply(engine, base, [], sites=[]):
        if f.evaluate(engine, checks) != original["start"]:
            raise ValueError("Different compact reference")
        results[BARE] = measure(engine, probes)
        matrices = f.decode(engine, base)
        for arm in pos.EDITS:
            print("Fitting", k, arm, flush=True)
            gains, history = f.teach(engine, matrices, k, lessons.pop(arm))
            if (
                not torch.isfinite(gains).all()
                or (gains[~f.mask(k).expand_as(gains)] != 1).any()
            ):
                raise ValueError("Unexpected unshared gain")
            with f.intervention(engine, matrices, gains):
                results[arm] = measure(engine, probes)
            if measure(engine, probes) != results[BARE]:
                raise ValueError("Failed rollback")
            files[arm] = {
                **e.write_file(gg, k, path(k, arm), gains.cpu()),
                "history": history,
            }
            print("Checked intervention", arm, flush=True)
        del matrices
    for arm, info in files.items():
        book = q.m.base.decode(gg, path(k, arm), info["sha256"])
        with r.trade.b.f.apply(engine, book, [], sites=[]):
            if measure(engine, probes) != results[arm]:
                raise ValueError("Failed prediction replay")
    with r.trade.b.f.apply(engine, even, [], sites=[]):
        if measure(engine, probes) != results[pos.EVEN]:
            raise ValueError("Failed original replay")
    p.verify(k)
    if fp != q.m.base.fingerprint(engine.model) or cfg != config(k):
        raise ValueError("Wider student changed")
    c.save(
        marker(k),
        cfg,
        {"scores": results, "files": files},
        lambda file: records(k, file),
    )
    print(
        "Verified",
        k,
        "numerical pairs",
        {
            name: sum(
                n == 2
                for label in ("arithmetic", "ordering")
                for n, _ in item[label + " answer"]
            )
            for name, item in results.items()
        },
        flush=True,
    )


def job(k):
    from campaign import Work

    return Work(
        "decision-positions-" + k,
        marker(k),
        ("./torch-run", "dense_decision_fit.py", k),
        (f.marker(k), e.marker(k)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main(*sys.argv[1:])
