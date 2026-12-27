"""Does an equal deliberation budget change which decisions the student needs to retain?"""

import argparse
import random
import time

from evidence_policy import COUNTS, ROOT, RULE, TESTS, cases, protocol
from extended_study import BATCH, LIMIT, configure
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from policy_train import student, trained
from route_transfer import load_checked
from teach_large import LargeTeacher
from width_study import SEEDS, parent, read

OUT = ROOT / "long"


def selected(tag):
    # Sample two per stratum. Index mod four balances comparison direction
    # and whether the retrieved winner differs from the irrelevant report.
    rng = random.Random({"test": 9687481, "blind": 9383887}[tag])
    return sorted(i for j in range(4) for i in rng.sample(range(j, COUNTS[tag], 4), 2))


def panel():
    return [
        q
        for tag in TESTS
        for i in selected(tag)
        for q in cases(tag)[i * 12 : i * 12 + 12]
    ]


def models(seed):
    return (parent(seed), student(seed), trained(seed, "soft"), trained(seed, "keys"))


def jobs(seed):
    from campaign import Work

    for model in (["teacher"] if seed == SEEDS[0] else []) + list(models(seed)):
        tool = (
            ("./vllm-run", "memory_watch.py")
            if model == "teacher"
            else ("./torch-run",)
        )
        yield Work(
            "policy-budget-" + model,
            OUT / model / "complete.json",
            (*tool, "policy_budget.py", model),
            (ROOT / model / "complete.json",),
        )


def config(model):
    identity = read(ROOT / model / "complete.json")["model"]
    return {
        "model": identity,
        "limit": LIMIT,
        "protocol": {tag: protocol(tag) for tag in TESTS},
        "ids": [r.uid for r in panel()],
    }


def run(model, *, teacher=None):
    if teacher is not None and (model != "teacher" or teacher.thinking):
        raise ValueError("Expected the unmodified direct teacher")
    meta = config(model)
    if model == "teacher":
        if path_for(model).name != meta["model"]:
            raise RuntimeError("Teacher changed")
        engine = (
            teacher
            if teacher is not None
            else LargeTeacher(context=1536, memory_fraction=0.695)
        )
        engine.thinking = True
        size = 24
    else:
        engine, identity = load_checked(model)
        if identity != meta["model"]:
            raise RuntimeError("Student changed")
        configure(engine)
        size = BATCH
    folder = OUT / model
    progress = folder / "progress.json"
    data = (
        read(progress)
        if progress.exists()
        else {"meta": meta, "rows": [], "seconds": 0}
    )
    n = len(data["rows"])
    if data["meta"] != meta or [r["uid"] for r in data["rows"]] != meta["ids"][:n]:
        raise ValueError("Incompatible progress")
    items = panel()
    for j in range(n, len(items), size):
        batch = items[j : j + size]
        start = time.monotonic()
        outputs = engine.generate([(RULE, x.user) for x in batch], LIMIT)
        for q, (text, tokens, done) in zip(batch, outputs, strict=True):
            data["rows"].append(
                {
                    "uid": q.uid,
                    "text": text if done else "",
                    "done": done,
                    "tokens": tokens,
                }
            )
        data["seconds"] += time.monotonic() - start
        write(progress, data)
        print(model, len(data["rows"]), round(data["seconds"], 1), flush=True)
    if model != "teacher" and fingerprint(engine.model) != meta["model"]:
        raise RuntimeError("Model drift")
    write(folder / "complete.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "model", choices=["teacher", *(m for seed in SEEDS for m in models(seed))]
    )
    run(p.parse_args().model)
