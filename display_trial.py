"""Change only the observation rendering or the answer deadline, in separate trials."""

import argparse
from functools import partial

import record_swap as s
from inquiry import write
from skills_probe import digest
from width_study import read

e, h, n = s.e, s.h, s.n
DECIMAL = "decimal"
LONG = "deliberating"
ROLES = (n.TEACHER, *n.ORDERED, n.PARENT, n.SOURCE, h.LEAD, "teacher")
SINGLE, SINGLE_ZERO, REPEAT = "single", "single-decimal", "repeat"
CONTROLS = (REPEAT, SINGLE, SINGLE_ZERO)
MODES = {DECIMAL: s.MODE, LONG: LONG, **dict.fromkeys(CONTROLS, s.MODE)}


def marker(k, trial):
    return s.ROOT / trial / k / "complete.json"


def spec(k, trial):
    mode = MODES[trial]
    catalog = read(h.SNAPSHOT)
    if trial in (DECIMAL, SINGLE_ZERO):
        catalog = s.as_decimal(catalog)
    return {
        **s.spec(k),
        "mode": mode,
        "limit": e.pr.MODES[mode],
        "trial": trial,
        **(
            {"slots": 1 if trial != REPEAT else e.pr.BATCH} if trial in CONTROLS else {}
        ),
        "printed": digest(catalog),
        "prior": read(s.marker(k))["digest"],
    }


def checked(k, trial):
    info = read(marker(k, trial))
    if info["spec"] != spec(k, trial) or info["digest"] != digest(info["rows"]):
        raise ValueError("Changed display experiment")
    return s.metrics(info["rows"], read(h.SNAPSHOT), MODES[trial])


def save(k, trial, rows, resources):
    s.checked(k)
    s.metrics(rows, read(h.SNAPSHOT), MODES[trial])
    write(
        marker(k, trial),
        {
            "spec": spec(k, trial),
            "rows": rows,
            "resources": resources,
            "digest": digest(rows),
        },
    )
    checked(k, trial)


async def teacher(engine, k, meta):
    import register_trial

    if k != "teacher":
        raise ValueError("Wrong engine")
    await register_trial.teacher(engine)
    for trial in (DECIMAL, LONG):
        mode = MODES[trial]
        if not marker(k, trial).exists():
            save(k, trial, await s.evaluate(engine, mode, decimal=trial == DECIMAL), {})
        checked(k, trial)


def jobs(trial):
    from campaign import Work

    for k in (n.TEACHER,) if trial in CONTROLS else ROLES:
        cmd = (".local/research-tools/bin/python", "-u")
        if k == "teacher":
            if trial == DECIMAL:
                continue
        else:
            cmd = ("flock", ".local/gpu.lock", *cmd, "memory_watch.py")
        yield Work(
            "display-" + trial + "-" + k,
            marker(k, trial),
            (*cmd, "display_trial.py", k, trial),
            (s.marker(k),),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=ROLES)
    p.add_argument("trial", choices=MODES)
    args = p.parse_args()
    k, trial = args.key, args.trial
    if k == "teacher":
        from tool_names import run_session

        run_session(
            k,
            {},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    else:
        save(
            k,
            trial,
            *e.run_student(
                k,
                MODES[trial],
                marker(k, trial).parent,
                evaluate_panel=partial(
                    s.evaluate, decimal=trial in (DECIMAL, SINGLE_ZERO)
                ),
                slots=1 if trial in (SINGLE, SINGLE_ZERO) else e.pr.BATCH,
            ),
        )


def outcomes(rows, mode, catalog):
    """Score paths, copied evidence and decisions separately at each paired trial."""
    data = {}
    for j, (panel, book) in enumerate(zip(rows, s.BOOKS, strict=True)):
        for q, rec in zip(s.items(j), panel, strict=True):
            uid = (j, q["uid"])
            if rec["uid"] != q["uid"] or uid in data:
                raise ValueError("Mismatched response")
            acts = rec["actions"]
            result = e.score(q, acts, catalog, e.pr.MODES[mode], book)
            history = tuple((kind, key) for kind, key, _ in acts)
            calls = [a for a in history if a[0] in ("facts", "web")]
            required = [(kind, e.keys(q)[kind]) for kind in e.NEEDS[q["need"]]]
            last, text = history[-1]
            magnitude = catalog[q["month"]]["magnitude"]
            cited = threshold = False
            if last == "answer" and result["sufficient"]:
                _, card, val = text.split()
                cited = card == q["card"] and float(val) == magnitude
                threshold = float(val) != magnitude and float(val) == q["threshold"]
            data[uid] = dict(
                history=history,
                affected=str(magnitude) == "7",
                path=calls == required,
                cited=cited,
                threshold=threshold,
                **result,
            )
    return data


def delta(a, b, affected):
    if set(a) != set(b) or any(a[k]["affected"] != b[k]["affected"] for k in a):
        raise ValueError("Unpaired trials")
    ids = {k for k in a if a[k]["affected"] == affected}

    def hits(x, field):
        return {k for k in ids if x[k][field]}

    old, new = hits(a, "minimal"), hits(b, "minimal")
    return (
        len(ids),
        *(len(hits(x, field)) for field in ("cited", "threshold") for x in (a, b)),
        len(old & new),
        len(old - new),
        len(new - old),
        sum(a[k]["history"] != b[k]["history"] for k in ids),
    )


def verified(k, trial=None):
    if trial is None:
        s.checked(k)
        path, mode = s.marker(k), s.MODE
    else:
        checked(k, trial)
        path, mode = marker(k, trial), MODES[trial]
    return outcomes(read(path)["rows"], mode, read(h.SNAPSHOT))


def report():
    from followups import row

    before = {k: verified(k) for k in s.FILES if s.marker(k).exists()}
    if not before:
        return []
    after = {
        (k, t): verified(k, t) for k in ROLES for t in MODES if marker(k, t).exists()
    }
    labels = {
        DECIMAL: "Decimal",
        LONG: "Long",
        REPEAT: "Repeat",
        SINGLE: "Single",
        SINGLE_ZERO: "Single decimal",
    }
    table, changes = [], []
    for k, a in before.items():
        for t in (None, *MODES):
            b = after.get((k, t)) if t else a
            if b is None:
                continue
            label = labels[t] if t else "Direct"
            mode = MODES[t] if t else s.MODE
            table.append(
                row(
                    s.FILES[k],
                    label,
                    e.pr.MODES[mode],
                    *(
                        sum(x[name] for x in b.values())
                        for name in (
                            "path",
                            "sufficient",
                            "cited",
                            "correct",
                            "minimal",
                            "cut",
                        )
                    ),
                )
            )
            if t is None or t == LONG:
                continue
            ref = after.get((k, SINGLE)) if t == SINGLE_ZERO else a
            if ref is None:
                continue
            for affected in (True, False):
                changes.append(row(s.FILES[k], label, *delta(ref, b, affected)))
    lines = [
        "## How often do correct requests lead to a grounded answer?",
        "",
        "The [display test](ACTIVATIONS.md#does-printing-a-trailing-zero-change-a-decision) separates requesting the right records from citing them and making a decision. Each row covers 384 trials. Exact calls compares the entire sequence of requests and arguments, including no calls when both records were supplied. A model can make the right calls and still fail to answer. Enough permits extra calls. Cited requires enough evidence and the right card number and value. Correct also requires the right verdict. Minimal requires a correct answer with exactly the required calls. Cut counts unfinished replies.",
        "",
        "Direct uses the original records. Decimal changes only the way one number is printed. Repeat uses the original format and batch size again. Single uses one GPU slot and one request at a time. Long uses the original format and allows intermediate reasoning, with the same 768-token limit for each model per turn. Each model uses its own long-answer template.",
        "",
        "| Model | Run | Tokens | Exact calls | Enough | Cited | Correct | Minimal | Cut |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]
    if changes:
        lines.extend(
            [
                "### Does an extra zero change the answer?",
                "",
                "The 32 trials concern the **same single observation** printed as 7 or 7.0. The 352 controls use other observations. All comparisons start from Direct except Single decimal, which starts from Single. Threshold counts grounded requests followed by reporting the comparison threshold in place of a different measurement. Kept, lost and added refer to minimal successes. Changed counts any change to the parsed actions or answer, ignoring token counts. Even identical inputs can vary across runs. This is an exploratory test prompted by observed errors.",
                "",
                "| Model | End run | Trials | Cited before | After | Threshold before | After | Kept | Lost | Added | Changed |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *changes,
                "",
            ]
        )
    return lines
