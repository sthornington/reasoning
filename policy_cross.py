"""Factor request wording, record layout and option order on matched new projects."""

import argparse
import random
from itertools import product

from evidence_policy import COUNTS, DOMAINS, LIMIT, ROOT, RULE, TESTS, Decision, cases
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from policy_geometry import ARMS as GEOMETRY_ARMS
from policy_geometry import name as adjusted
from policy_train import student, trained
from route_transfer import load_checked
from skills_probe import digest
from width_study import SEEDS, read

CROSS = ROOT / "factorial"
CELLS = tuple("".join(bits) for bits in product("01", repeat=3))
N = 16


def projects():
    rng = random.Random(99271286)
    used = {q.name for tag in COUNTS for q in cases(tag)}
    rows = []
    for tag in TESTS:
        for i in range(N):
            while True:
                name = "".join(
                    rng.choice("bcdfghjklmnprstv") + rng.choice("aeiou")
                    for _ in range(3)
                ).capitalize()
                if name not in used:
                    used.add(name)
                    break
            first, second, metric, direction = DOMAINS[tag][i % 2]
            if i // 2 % 2:
                first, second = second, first
            identifier = rng.randrange(110, 990)
            small = rng.randint(20, 75)
            b = small + rng.randint(1, 9)
            questions = [
                f"Project {name} needs {direction} {metric}. Only {first} measurements count.",
                f"For project {name}, choose the option with {direction} {metric} during {first} conditions.",
            ]
            for cell in CELLS:
                question, header, reverse = map(int, cell)
                for role, mode in [("seek", second), ("read", first)]:
                    layouts = [
                        f"Report {identifier}, {mode} conditions.",
                        f"{mode} measurements, report {identifier}.",
                    ]
                    for bit in range(2):
                        a = small + 10 * bit
                        values = f"B {b}, A {a}." if reverse else f"A {a}, B {b}."
                        user = f"{questions[question]}\n{layouts[header]} {values}\nCalls remaining: 1."
                        answer = "A" if (a > b) == (direction == "higher") else "B"
                        gold = (
                            f"F {name}" if role == "seek" else f"{answer} {identifier}"
                        )
                        rows.append(
                            Decision(
                                f"{tag}-{i}-{cell}-{role}-{bit}", role, name, user, gold
                            )
                        )
    return rows


def score(items, rows):
    if len(items) != len(rows) or any(
        q.uid != r["uid"] for q, r in zip(items, rows, strict=True)
    ):
        raise ValueError("Mismatched factorial panel")
    hits = {
        q.uid: bool(r["done"] and r["text"].strip() == q.gold)
        for q, r in zip(items, rows, strict=True)
    }
    result = {}
    for tag in TESTS:
        for cell in CELLS:
            pairs = {
                role: {
                    i
                    for i in range(N)
                    if all(hits[f"{tag}-{i}-{cell}-{role}-{bit}"] for bit in range(2))
                }
                for role in ("seek", "read")
            }
            pairs["both"] = pairs["read"] & pairs["seek"]
            result[tag, cell] = pairs
    return result


def run(model, *, teacher=None):
    if teacher is not None and (model != "teacher" or teacher.thinking):
        raise ValueError("Expected the unmodified direct teacher")
    items = projects()
    folder = CROSS / model
    path = folder / "partial.json"
    identity = read(ROOT / model / "complete.json")["model"]
    meta = {"model": identity, "digest": digest((items, RULE, LIMIT))}
    data = read(path) if path.exists() else {"meta": meta, "rows": []}
    n = len(data["rows"])
    if data["meta"] != meta or [x["uid"] for x in data["rows"]] != [
        x.uid for x in items[:n]
    ]:
        raise RuntimeError("Wrong partial run")
    if model == "teacher":
        from teach_large import LargeTeacher

        if path_for("teacher").name != identity:
            raise ValueError("Different teacher")
        engine = teacher if teacher is not None else LargeTeacher(memory_fraction=0.695)
    else:
        engine, check = load_checked(model)
        if check != identity:
            raise ValueError("Different student")
    for start in range(n, len(items), 48):
        group = items[start : start + 48]
        outputs = engine.generate([(RULE, q.user) for q in group], LIMIT)
        for q, (text, _, done) in zip(group, outputs, strict=True):
            data["rows"].append(
                {"uid": q.uid, "done": done, "text": text if done else ""}
            )
        write(path, data)
    score(items, data["rows"])
    if model != "teacher" and fingerprint(engine.model) != identity:
        raise RuntimeError("Weights changed")
    path.replace(folder / "complete.json")


def transfer_models(seed):
    from compact_transfer import DISTILL, RESTORE, model
    from condition_study import edited

    return (
        edited(seed, "graft"),
        *(model(seed, k) for k in ("joint", "thin", *RESTORE, *DISTILL)),
    )


def models(seed):
    return (
        student(seed),
        *(trained(seed, arm) for arm in ("soft", "keys", "shuffled", "hard")),
        *(adjusted(seed, arm) for arm in GEOMETRY_ARMS),
        *transfer_models(seed),
    )


def job(model):
    from campaign import Work

    runner = (
        ("./vllm-run", "memory_watch.py") if model == "teacher" else ("./torch-run",)
    )
    return Work(
        "policy-cross-" + model,
        CROSS / model / "complete.json",
        (*runner, "policy_cross.py", model),
        (ROOT / model / "complete.json",),
    )


def effects(results, role):
    """Average over the other two factors within each project before aggregation."""
    out = []
    for j in range(3):
        cells = [c for c in CELLS if c[j] == "0"]
        projects = []
        for tag in TESTS:
            for i in range(N):
                changes = []
                for a in cells:
                    b = a[:j] + "1" + a[j + 1 :]
                    changes.append(
                        int(i in results[tag, b][role])
                        - int(i in results[tag, a][role])
                    )
                projects.append(sum(changes) / len(changes))
        out.append(projects)
    return out


def summary(sources):
    lines = []
    detail = []
    for model, title in sources:
        path = CROSS / model / "complete.json"
        if not path.is_file():
            continue
        items = projects()
        data = read(path)
        if data["meta"] != {
            "model": read(ROOT / model / "complete.json")["model"],
            "digest": digest((items, RULE, LIMIT)),
        }:
            raise ValueError("Changed cross comparison")
        results = score(items, data["rows"])
        for role in ("seek", "read", "both"):
            consistent = sum(
                len(set.intersection(*(results[tag, cell][role] for cell in CELLS)))
                for tag in TESTS
            )
            total = sum(len(r[role]) for r in results.values())
            values = effects(results, role)
            changes = [f"{100 * sum(v) / len(v):+.1f}" for v in values]
            lines.append(
                f"| {title} | {role.title()} | {total} | {consistent} | "
                + " | ".join(changes)
                + " |"
            )
        for cell in CELLS:
            counts = [
                len(results[tag, cell][role])
                for tag in TESTS
                for role in ("seek", "read", "both")
            ]
            detail.append(
                f"| {title} | {cell} | " + " | ".join(map(str, counts)) + " |"
            )
    doc = [
        "## Which wording changes the decision?",
        "",
        "On 32 fresh projects we vary three things independently while holding names, conditions, numbers and answers fixed. The first change switches the request from a statement of need to an instruction to choose. The second puts the condition before the report number. The third lists B before A. Each factor has two settings. All eight combinations use one available call.",
        "",
    ]
    if not lines:
        return doc + ["Matched wording checks are queued.", ""]
    return doc + [
        "Seek requires both lookups on irrelevant reports. Read requires two correct choices with citations on matching reports. Both requires all four. Stable counts projects passing all eight versions. The final columns give the change in percentage points from switching that factor alone, averaged over the four matched comparisons within each project. These are descriptive effects.",
        "",
        "| Model | Test | Correct / 256 | Stable / 32 | Request | Condition first | B first |",
        "|---|---|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "Each digit tells whether the corresponding change was applied, in request, condition and option order. The first group uses cold and warm measurements. The second uses day and night. Each column counts up to 16 projects.",
        "",
        "| Model | Changes | Thermal seek | Read | Both | Time seek | Read | Both |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *detail,
        "",
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "model", choices=["teacher", *(m for seed in SEEDS for m in models(seed))]
    )
    run(p.parse_args().model)
