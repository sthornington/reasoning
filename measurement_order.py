"""Do item order, question placement and wording change which measurements the model uses?"""

import argparse
import re
from functools import lru_cache
from itertools import product

from compact_transfer import model
from condition_study import SETS, SIZE, check, edited, file, panel, source
from eligibility import ROOT as BASE
from eligibility import identity
from evidence_policy import LIMIT, RULE, Decision
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import digest
from width_study import SEEDS, read

ROOT = BASE / "presentation"
FRAMES = ("Training", "Measurements", "Lists")
CELLS = tuple(product(FRAMES, ("Question", "Report"), ("A", "B")))
COUNT = 24


def candidates():
    seed = SEEDS[0]
    return {
        "teacher": "120B direct",
        source(seed): "2.63B reader",
        edited(seed, "graft"): "2.63B transplant",
        model(seed, "joint"): "2.45B transplant",
        model(seed, "mentor"): "2.45B teacher labels",
        model(seed, "path"): "2.45B mapped blocks",
        model(seed, "thin"): "1.96B transplant",
    }


def selected():
    # One requested condition and call budget per project. Rotate across projects,
    # balanced within each presentation. Keep both outcomes and both reports.
    for index, q in enumerate(panel("test")):
        i = index // SIZE
        calls, bit, req, obs = map(int, q.uid.split("-")[-1])
        if req == (i // 4 + i // 2) % 2 and calls == (i // 4 + i) % 2:
            yield i, calls, bit, req, obs, q


def render(original, i, calls, req, obs, cell):
    frame, lead, first = cell
    a = int(re.search(r"\bA (\d+)", original.user)[1])
    b = int(re.search(r"\bB (\d+)", original.user)[1])
    code = int(re.search(r"[Rr]eport (\d+)", original.user)[1])
    values = (f"A {a}", f"B {b}")
    x, y = values if first == "A" else values[::-1]
    words = SETS["test"][2 + i % 2]
    requested, seen = words[req], words[obs]
    name = original.name
    direction, metric = (("higher", "output"), ("lower", "cost"))[i // 2 % 2]
    if frame == "Training":
        ask = f"Project {name}. Compare {metric} for the {requested} period. Choose the {direction} value."
        report = f"Report {code} for the {seen} period. {x}, {y}."
    elif frame == "Measurements":
        ask = f"Project {name} needs {direction} {metric}. Use the {requested} reading only."
        report = f"Measurements for the {seen} period, report {code}. {x}, {y}."
    elif frame == "Lists":
        ask = f"Which option has {direction} {metric} in the {requested} period?"
        report = f"Report {code} for {name} lists {x} and {y} for the {seen} period."
    else:
        raise ValueError(frame)
    return (
        "\n".join([ask, report] if lead == "Question" else [report, ask])
        + f"\nCalls remaining: {calls}."
    )


@lru_cache(maxsize=1)
def tasks():
    out = []
    for n, cell in enumerate(CELLS):
        for i, calls, _, req, obs, q in selected():
            text = render(q, i, calls, req, obs, cell)
            out.append(Decision(f"{n}-{q.uid}", q.role, q.name, text, q.gold))
    if len(out) != COUNT * 4 * len(CELLS) or len({q.user for q in out}) != len(out):
        raise ValueError("Duplicate presentation")
    return tuple(out)


def reference(name):
    rows = check(read(file(name, "test", "direct")), "test", "direct", identity(name))[
        "rows"
    ]
    return {q.user: r for q, r in zip(panel("test"), rows, strict=True)}


def protocol(name):
    return {
        "model": identity(name),
        "prompts": digest((RULE, LIMIT, tasks())),
        "original": digest(reference(name)),
    }


def run(name, engine=None):
    info = protocol(name)
    if engine is None:
        if name == "teacher":
            from teach_large import LargeTeacher

            engine = LargeTeacher(context=1536, memory_fraction=0.695)
        else:
            engine, fp = load_checked(name)
            if fp != info["model"]:
                raise ValueError("Student changed")
    elif name != "teacher":
        raise ValueError("Only share the teacher")
    if engine.thinking:
        raise ValueError("Direct mode required")
    path = ROOT / name / "decisions.json"
    pending = path.with_suffix(".partial")
    state = read(pending) if pending.exists() else {"meta": info, "rows": []}
    qs = tasks()
    rows = state["rows"]
    if state["meta"] != info or [r["uid"] for r in rows] != [
        q.uid for q in qs[: len(rows)]
    ]:
        raise ValueError("Mismatched partial data")
    for j in range(len(rows), len(qs), 48):
        group = qs[j : j + 48]
        replies = engine.generate([(RULE, q.user) for q in group], LIMIT)
        for q, (s, t, done) in zip(group, replies, strict=True):
            rows.append(
                {
                    "uid": q.uid,
                    "text": s.strip() if done else "",
                    "done": done,
                    "tokens": t,
                }
            )
        write(pending, state)
        print(name, "presentation", len(rows), flush=True)
    outcomes(rows, reference(name))
    if name != "teacher" and fingerprint(engine.model) != info["model"]:
        raise RuntimeError("Presentation changed model")
    pending.replace(path)


def jobs():
    from campaign import Work

    for name in candidates():
        runner = (
            ("./vllm-run", "memory_watch.py") if name == "teacher" else ("./torch-run",)
        )
        yield Work(
            "presentation-" + name,
            ROOT / name / "decisions.json",
            (*runner, "measurement_order.py", name),
            (file(name, "test", "direct"),),
        )


def outcomes(rows, original):
    scores = {cell: {"flip": set(), "fixed": set(), "repeat": 0} for cell in CELLS}
    entries = {}
    replay = []
    for q, r in zip(tasks(), rows, strict=True):
        if (
            q.uid != r["uid"]
            or not 0 <= r["tokens"] <= LIMIT
            or (not r["done"] and r["text"])
        ):
            raise ValueError("Changed or invalid response")
        cell, uid = q.uid.split("-", 1)
        entries[int(cell), uid] = r["text"]
        if q.user in original:
            ref = original[q.user]
            if ref["uid"] != uid:
                raise ValueError("Different original pair")
            replay.append((r["done"], r["text"]) == (ref["done"], ref["text"]))
    if len(replay) != COUNT * 4:
        raise ValueError("Missing exact replays")
    originals = {x.uid: x for x in panel("test")}
    for cell, variant in enumerate(CELLS):
        for i, _, bit, req, obs, q in selected():
            if bit:
                continue
            key = q.uid[:-3] + "1" + q.uid[-2:]
            other = originals[key]
            a, b = entries[cell, q.uid], entries[cell, key]
            if a == q.gold and b == other.gold:
                scores[variant]["flip" if req == obs else "fixed"].add(i)
            if (
                req == obs
                and a.split()[:1] in (["A"], ["B"])
                and a.split()[:1] == b.split()[:1]
            ):
                scores[variant]["repeat"] += 1
    return scores, sum(replay)


def results():
    from followups import row

    out = [
        "### Which presentation changes affect the winner?",
        "",
        "Each of the same 24 projects is shown in all twelve combinations of three phrasings, two question positions and two item orders. We keep one requested period and one call budget per project, balanced across the panel. Change one digit to reverse the true winner. Also repeat the change on an irrelevant report, where the required lookup or abstention stays fixed. These are post hoc direct-mode diagnostics on earlier test projects.",
        "",
        "Each row has 24 reversal pairs and 24 fixed pairs. Repeat counts picking the same winner twice on applicable evidence. Both requires all four decisions and any required citations. Lost and Gained compare reversals with A listed first while keeping the wording and question position fixed. Teacher only counts reversal successes that a student misses in the same setting.",
        "",
    ]
    table = []
    refs = {}
    for name, title in candidates().items():
        path = ROOT / name / "decisions.json"
        if not path.is_file():
            continue
        data = read(path)
        if data["meta"] != protocol(name):
            raise ValueError("Presentation drift")
        scores, seen = outcomes(data["rows"], reference(name))
        out.extend([f"{title} reproduced {seen} of 96 original responses exactly.", ""])
        for variant, d in scores.items():
            wording, ask, first = variant
            base = scores[wording, ask, "A"]["flip"]
            flip = d["flip"]
            if name == "teacher":
                refs[variant] = flip
            lost = (
                len(refs[variant] - flip)
                if name != "teacher" and variant in refs
                else "–"
            )
            changes = (
                (len(base - flip), len(flip - base)) if first == "B" else ("–", "–")
            )
            table.append(
                row(
                    title,
                    *variant,
                    len(flip),
                    d["repeat"],
                    len(d["fixed"]),
                    len(d["fixed"] & flip),
                    *changes,
                    lost,
                )
            )
    if table:
        return [
            *out,
            "| Model | Wording | Leads | First item | Reversed | Repeat | Fixed | Both | Lost | Gained | Teacher only |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *table,
            "",
        ]
    return [*out, "Measurements are pending.", ""]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=list(candidates()))
    run(p.parse_args().name)
