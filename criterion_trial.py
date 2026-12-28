"""Offline transfer of opposite comparisons, decoy invariance and abstention."""

import argparse
import asyncio
import random
from pathlib import Path

import compact_lora_trial as t
import residual_lora as residual
import verdict_fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

c, e, p, r = t.c, t.e, t.p, t.r
ROOT = verdict_fit.v.ROOT / "criteria"
SEED = 416287
SYSTEM = "Use only the supplied test results. Each unit is independent. Answer with one word. Use YES if the stated condition holds, NO if it does not, or UNKNOWN if the requested measurement is unavailable."
MEASURES = (("thickness", "mm"), ("flow", "L/s"), ("mass", "kg"), ("duration", "s"))
ANCESTORS = {
    "distilled-plain": "3.22B Q3 original",
    p.quick.f.h.LEAD: "3.22B Q3 nineteen sorted",
    "distilled-energy": "3.22B Q3 all sorted",
    "cut-before": "2.69B original",
    "cut-joint": "2.69B nineteen sorted",
    "cut-after": "2.69B all sorted",
    "gain-before": "2.69B original, refit",
    "gain-teacher": "2.69B nineteen sorted, refit",
    "gain-after": "2.69B all sorted, refit",
    p.x.DONOR: "2.69B donor",
    p.x.SOURCE: "2.08B before scale fit",
    "rank-energy": "2.08B energy sort",
}
REPAIRS = {k: "2.69B " + label for k, label in residual.ARMS.items()}
FILES = {
    "teacher": "120B teacher",
    e.TRAINED: "3.22B Q4",
    **ANCESTORS,
    p.SOURCE: "2.08B",
    r.SOURCE: "1.71B",
    **c.ARMS,
    **c.VARIED,
    **c.CROSSED,
    **REPAIRS,
}
LONG_FILES = ("teacher", e.TRAINED, p.SOURCE, r.SOURCE, *c.CROSSED)
PARENTS = {
    **{k: v for k, v in p.quick.PARENTS.items() if k in FILES},
    p.x.DONOR: p.quick.f.SOURCE,
    r.SOURCE: p.SOURCE,
    **dict.fromkeys(c.ADAPTERS, r.SOURCE),
    **dict.fromkeys(REPAIRS, residual.SOURCE),
}


def panel():
    rng = random.Random(SEED)
    labels = rng.sample(range(110, 990), 32)
    levels = rng.sample(
        [n for n in range(22, 185) if n % 10 not in (0, 1, 9) and not 60 <= n < 85], 16
    )
    records = []
    for i, cut in enumerate(levels):
        main, second = labels[2 * i : 2 * i + 2]
        measure, unit = MEASURES[i % 4]
        cutoff = f"{cut / 10:.1f} {unit}"
        for up in (False, True):
            if (i // 4 + i) % 2:
                cond = "no less than" if up else "strictly lower than"
                question = f"Check unit {main}. Is its {measure} {cond} {cutoff}?"
            else:
                cond = "at least" if up else "below"
                question = f"Does unit {main} have a {measure} {cond} {cutoff}?"
            for hit, decoy in [
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
                (None, (i // 8 + i) % 2),
            ]:
                high = cut + (i // 8 + i // 2) % 2
                value = high if hit else cut - 1
                irrelevant = cut + (4 if decoy else -4)
                target = f"Unit {main}. {measure.title()} {value / 10:.1f} {unit}."
                other = (
                    f"Unit {second}. {measure.title()} {irrelevant / 10:.1f} {unit}."
                )
                rows = [target, other] if hit is not None else [other]
                if (i // 4 + i // 8 + i // 2) % 2:
                    rows.reverse()
                text = "\n".join([*rows, question])
                gold = (
                    "UNKNOWN"
                    if hit is None
                    else ("YES" if ((value >= cut) if up else (value < cut)) else "NO")
                )
                if hit is not None and (gold == "YES") != (bool(hit) == up):
                    raise ValueError("Unbalanced decision")
                records.append(
                    {
                        "uid": f"{i}-{int(up)}-{hit}-{decoy}",
                        "group": i,
                        "up": up,
                        "hit": hit,
                        "decoy": decoy,
                        "user": text,
                        "gold": gold,
                    }
                )
    rng.shuffle(records)
    if (
        len({v["user"] for v in records}) != 160
        or len({v["uid"] for v in records}) != 160
    ):
        raise ValueError("Invalid panel")
    return records


def marker(k, mode):
    if k not in FILES or mode not in e.pr.MODES:
        raise ValueError("Unregistered model")
    return ROOT / k / (mode + ".json")


def spec(k, mode):
    base = r.SOURCE if k in c.ADAPTERS else k
    if k in REPAIRS:
        base = residual.SOURCE
    cfg = {
        "model": e.rev.fingerprint(base),
        "prompts": digest((SYSTEM, panel())),
        "mode": mode,
        "limit": e.pr.MODES[mode],
        "version": 1,
    }
    if k in c.ADAPTERS:
        records = verdict_fit.checked() if k in c.CROSSED else c.checked(k in c.VARIED)
        cfg["adapter"] = records[k]["sha256"]
    if k in REPAIRS:
        cfg["adapter"] = residual.checked()[k]["sha256"]
    return cfg


def score(rows, mode, *, questions=None):
    solved = set()
    correct = set()
    missing = set()
    inappropriate = invalid = cut = 0
    for q, result in zip(
        panel() if questions is None else questions, rows, strict=True
    ):
        pred = result["answer"]
        if (
            result["uid"] != q["uid"]
            or pred not in ("YES", "NO", "UNKNOWN", "invalid", "cut")
            or not 0 <= result["tokens"] <= e.pr.MODES[mode]
        ):
            raise ValueError("Inconsistent response")
        invalid += int(pred == "invalid")
        cut += int(pred == "cut")
        inappropriate += int(q["hit"] is not None and pred == "UNKNOWN")
        if pred == q["gold"]:
            solved.add(q["uid"])
            if q["hit"] is None:
                missing.add((q["group"], q["up"]))
            else:
                correct.add((q["group"], q["up"], q["hit"], q["decoy"]))
    reverse = {a for a in correct if a[1] and (a[0], False, a[2], a[3]) in correct}
    numeric = {a for a in correct if a[2] and (a[0], a[1], 0, a[3]) in correct}
    stable = {a for a in correct if a[3] and (a[0], a[1], a[2], 0) in correct}
    complete = {i for i in range(16) if sum(a[0] == i for a in correct) == 8}
    return {
        "wins": solved,
        "known": len(correct),
        "missing": len(missing),
        "extra": inappropriate,
        "reverse": len(reverse),
        "number": len(numeric),
        "stable": len(stable),
        "complete": len(complete),
        "all": sum((i, True) in missing and (i, False) in missing for i in complete),
        "invalid": invalid,
        "cut": cut,
    }


def checked(k, mode):
    result = read(marker(k, mode))
    if result["spec"] != spec(k, mode) or result["digest"] != digest(result["rows"]):
        raise ValueError("Changed decisions")
    return score(result["rows"], mode)


async def evaluate(engine, mode, items=None, *, questions=None, system=SYSTEM):
    if items is not None:
        raise ValueError("Unexpected selection")
    qs = panel() if questions is None else questions
    responses = engine.generate([(system, q["user"]) for q in qs], e.pr.MODES[mode])
    result = []
    for q, (text, length, done) in zip(qs, responses, strict=True):
        answer = text.strip().upper()
        if not done:
            answer = "cut"
        elif answer not in ("YES", "NO", "UNKNOWN"):
            answer = "invalid"
        result.append({"uid": q["uid"], "answer": answer, "tokens": length})
    return result


def save(k, mode, rows, resources):
    out = score(rows, mode)
    write(
        marker(k, mode),
        {
            "spec": spec(k, mode),
            "rows": rows,
            "digest": digest(rows),
            "cost": resources,
        },
    )
    if checked(k, mode) != out:
        raise ValueError("Scoring disagreement")
    print(k, mode, out["known"], out["missing"], out["all"], flush=True)


async def teacher(engine, k, meta):
    for mode in e.pr.MODES:
        if not marker(k, mode).exists():
            save(k, mode, await evaluate(engine, mode), {})
        checked(k, mode)


def adapter(k, mode, *, config=spec, path=marker, evaluator=evaluate, files=None):
    cfg = config(k, mode)
    if files is not None:
        model, edit = files
    elif k in REPAIRS:
        model, edit = residual.b.path(residual.SOURCE), residual.path(k)
    else:
        model, edit = p.path(r.SOURCE), c.path(k)
    log = path(k, mode).with_suffix(".log")
    log.parent.mkdir(parents=True, exist_ok=True)

    def verify():
        if checksum(model) != cfg["model"] or checksum(edit) != cfg["adapter"]:
            raise ValueError("Changed student")

    verify()
    with (
        log.open("w") as out,
        e.server(
            model,
            str(e.BINS / "llama-server"),
            slots=e.pr.BATCH,
            log=out,
            show_buffers=True,
            context_per_slot=e.pr.CONTEXT,
            adapter=edit,
        ) as client,
    ):
        e.pr.check_template(client)
        active = client.request("/lora-adapters")
        if (
            len(active) != 1
            or active[0]["scale"] != 1
            or not Path(active[0]["path"]).samefile(edit)
        ):
            raise ValueError("Inactive LoRA")
        engine = e.Student(client, mode, e.pr.BATCH)
        rows = asyncio.run(evaluator(engine, mode))
    verify()
    return rows, {
        "buffers": t.budgets(log.read_text(errors="replace"), k, adapter=True),
        "seconds": sum(v[-1] for v in engine.engine.calls),
    }


def jobs(mode, *, ancestors=False):
    from campaign import Work

    for k in FILES:
        if (
            (k in ANCESTORS) != ancestors
            or k == "teacher"
            or (mode == t.LONG and k not in LONG_FILES)
        ):
            continue
        deps = [verdict_fit.v.DONE]
        if k in ANCESTORS:
            deps.append(p.quick.marker(k))
        if k in REPAIRS:
            deps.extend([residual.DONE, marker(residual.SOURCE, mode)])
        if k in c.ADAPTERS:
            deps.append(t.marker(k, t.MODE))
        if mode == t.LONG:
            deps.extend([marker(k, t.MODE), marker("teacher", mode)])
        yield Work(
            "criterion-" + mode + "-" + k,
            marker(k, mode),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "criterion_trial.py",
                k,
                mode,
            ),
            tuple(deps),
        )


def retention(before, after):
    """Keep gains separate from losses for each kind of evidence."""
    events = (before & after, before - after, after - before)
    missing = {q["uid"] for q in panel() if q["hit"] is None}
    return [len(event - missing) for event in events] + [
        len(event & missing) for event in events
    ]


def report():
    from followups import row

    lines = []
    changes = []
    for mode, limit in e.pr.MODES.items():
        keys = [k for k in FILES if marker(k, mode).exists()]
        if not keys:
            continue
        stats = {k: checked(k, mode) for k in keys}
        teacher_wins = stats["teacher"]["wins"] if "teacher" in stats else None
        if not lines:
            lines.extend(
                [
                    "## Can comparison training transfer to a new decision?",
                    "",
                    "In this [offline test](ACTIVATIONS.md#can-the-comparison-transfer-outside-the-catalog) the model has to identify the right unit and apply a threshold. The 128 answerable questions form 64 pairs along each axis. Direction flips the comparison, Value changes the target measurement and Decoy changes only an unrelated reading. Count pairs with both answers correct. Unknown requires abstention when the target is missing. Extra counts abstentions despite enough evidence. Full requires all ten answers in one group. Lost and Added compare individual successes against the 120B teacher under the same reply policy. A dash means pending.",
                    "",
                    "| Tokens | File | Known /128 | Direction /64 | Value /64 | Decoy /64 | Unknown /32 | Extra /128 | Full /16 | Invalid | Limit | Lost | Added |",
                    "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
        for k, result in stats.items():
            wins = result["wins"]
            if mode == t.MODE and (parent := PARENTS.get(k)) in stats:
                changes.append(
                    row(
                        FILES[parent],
                        FILES[k],
                        *retention(stats[parent]["wins"], wins),
                    )
                )
            lines.append(
                row(
                    limit,
                    FILES[k],
                    *(
                        result[metric]
                        for metric in (
                            "known",
                            "reverse",
                            "number",
                            "stable",
                            "missing",
                            "extra",
                            "all",
                            "invalid",
                            "cut",
                        )
                    ),
                    len(teacher_wins - wins) if teacher_wins is not None else "–",
                    len(wins - teacher_wins) if teacher_wins is not None else "–",
                )
            )
    if changes:
        lines.extend(
            [
                "",
                "### Which measurement decisions survived each edit?",
                "",
                "We added the intermediate files after observing losses in both smaller models. Compare the same 24-token questions before and after each step. Kept and Lost divide the earlier correct answers. Added counts new successes. The first three columns of counts cover 128 answerable questions and the last three cover 32 missing measurements. Each adapter is compared with its own unadapted file. The 16 groups reuse evidence across questions.",
                "",
                "| Before | After | Kept | Lost | Added | Unknown kept | Unknown lost | Unknown added |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
                *changes,
            ]
        )
    return [*lines, ""] if lines else []


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=tuple(k for k in FILES if k != "teacher"))
    parser.add_argument("mode", choices=e.pr.MODES)
    args = parser.parse_args()
    k, mode = args.key, args.mode
    rows, cost = (
        adapter(k, mode)
        if k in c.ADAPTERS or k in REPAIRS
        else e.run_student(k, mode, marker(k, mode).parent, evaluate_panel=evaluate)
    )
    save(k, mode, rows, cost)
