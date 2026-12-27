"""Recheck deployed action choices on reused and reworded questions."""

import argparse

import matched_positions as matched
import source_map as s
import source_order as layout
from evidence_choice import rev
from inquiry import write
from skills_probe import digest
from width_study import read

e = s.e
BASE = s.p.BASE / "independent"
EXTRA = {
    "distilled-plain": "Original order",
    "distilled-blocks": "Whole blocks",
    **{k: s.ARMS[a] for k, a in s.KEYS.items()},
    **layout.KEYS,
}
MODELS = {"teacher": "120B", e.TRAINED: "Trained Q4", e.SORTED: "Sorted file", **EXTRA}


def fresh():
    result = []
    for q in e.questions():
        cutoff = (6.75, 7.25)[int(q["uid"].split("-")[1]) % 2]
        direction = "at least" if q["above"] else "below"
        user = f"During the month assigned to the {q['name']} exhibit, was the global maximum earthquake magnitude {direction} {cutoff:.2f}?"
        result.append({**q, "q": user, "threshold": cutoff})
    return result


def marker(k):
    return BASE / k / "verified.json"


def spec(k):
    return {**e.spec(k, "direct"), "reworded": digest(fresh())}


def verify(k):
    data = read(marker(k))
    if data["spec"] != spec(k) or data["digest"] != digest(data["rows"]):
        raise ValueError("Different evidence run")
    catalog = read(e.SNAPSHOT)
    results = []
    for q, row in zip(fresh(), data["rows"], strict=True):
        if q["uid"] != row["uid"]:
            raise ValueError("Changed question order")
        results.append(e.score(q, row["actions"], catalog, 24))
    return results


def save(k, rows, resources):
    write(
        marker(k),
        {"spec": spec(k), "rows": rows, "digest": digest(rows), "resources": resources},
    )
    verify(k)


def run(k, study):
    if study == "original":
        e.student(k, "direct")
    elif study == "deliberating":
        e.student(k, "deliberating")
    elif study == "reworded":
        save(k, *e.run_student(k, "direct", marker(k).parent, fresh()))
    else:
        fp, rows = rev.run_student(
            k,
            "direct",
            matched.tokens()["data"],
            matched.prompts(),
            matched.BASE,
            matched.SPLIT,
        )
        write(matched.marker(k), matched.record(k, fp, rows))
        matched.checked(k)


def launcher():
    return (
        "flock",
        ".local/gpu.lock",
        ".local/research-tools/bin/python",
        "-u",
        "memory_watch.py",
        "source_trial.py",
    )


def long_jobs():
    from campaign import Work

    for k in EXTRA:
        yield Work(
            "source-deliberating-" + k,
            e.marker(k, "deliberating"),
            (*launcher(), k, "deliberating"),
            (
                marker(k),
                e.marker("teacher", "deliberating"),
                e.marker(e.SORTED, "deliberating"),
            ),
        )


def jobs():
    from campaign import Work

    cmd = launcher()
    yield Work("source-layout-build", layout.DONE, ("./run-source-order",), (s.DONE,))
    yield Work(
        "source-layout-uniform",
        layout.CONTROL_DONE,
        ("./run-source-order", "--uniform"),
        (layout.DONE,),
    )
    for k in EXTRA:
        parent = (
            layout.marker(k)
            if k in layout.KEYS
            else s.DONE
            if k in s.KEYS
            else s.p.t.DONE
        )
        yield Work(
            "source-original-" + k,
            e.marker(k, "direct"),
            (*cmd, k, "original"),
            (parent, e.SNAPSHOT),
        )
    for k in MODELS:
        if k != "teacher":
            yield Work(
                "source-reworded-" + k,
                marker(k),
                (*cmd, k, "reworded"),
                (e.marker(k, "direct"), e.SNAPSHOT),
            )
    for k in (*s.KEYS, *layout.KEYS):
        yield Work(
            "source-matched-" + k,
            matched.marker(k),
            (*cmd, k, "guard"),
            (marker(k), matched.INPUTS),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=set(MODELS) - {"teacher"})
    p.add_argument("study", choices=("original", "reworded", "guard", "deliberating"))
    args = p.parse_args()
    run(args.key, args.study)
