"""Separate failures to complete the information game from incorrect answers."""

import time
from collections import Counter
from pathlib import Path

import dense_one_probe as p
from binding_portable import checksum
from width_study import read

DONE = p.ROOT / "budgets.json"
LIMITS = (24, 2048)


def cfg():
    return {
        **p.config(p.TEACHER),
        "extension": checksum(Path(__file__)),
        "reference": read(p.marker(p.TEACHER))["digest"],
        "limits": list(LIMITS),
        "context": 3072,
    }


def breakdown(questions, rows, limit):
    counts = Counter()
    exact = set()
    for (key, _, expected), (text, n, done) in zip(questions, rows, strict=True):
        label = "opening" if key[-1] == "open" else "branches"
        if not done:
            if n != limit or text:
                raise ValueError("Unaccounted early termination")
            status = "timeout"
        else:
            value = p.decode(text, key[-1])
            if value == expected:
                exact.add(key)
                status = "correct"
            elif not value:
                status = "format"
            else:
                status = "wrong"
        counts[label, status] += 1
    return counts, exact


def validate(doc):
    if set(doc) != {str(k) for k in LIMITS}:
        raise ValueError("Incomplete budget study")
    out = {}
    for cap in LIMITS:
        trial = doc[str(cap)]
        result = p.validate(
            {"role": p.TEACHER, "budget": cap}, {"trials": {"first": trial}}
        )
        breakdown(p.tasks(), trial["rows"], cap)
        out[cap] = result
    return out


def checked(path=DONE):
    data = p.c.load(path, cfg())
    return data, validate(data)


def run(model=None):

    if DONE.exists():
        return checked()
    spec = cfg()
    p.checked(p.TEACHER)
    requests = [q[1] for q in p.tasks()]
    if model is None:
        from teach_large import LargeTeacher

        model = LargeTeacher(context=spec["context"], memory_fraction=0.695)
    trials = {}
    for cap in LIMITS:
        model.thinking = cap > 24
        outputs = []
        start = time.monotonic()
        for j in range(0, len(requests), spec["batch"]):
            batch = requests[j : j + spec["batch"]]
            answers = model.generate(batch, cap)
            if len(answers) != len(batch):
                raise ValueError("Missing answer")
            outputs.extend(answers)
        trials[str(cap)] = p.trial(outputs, time.monotonic() - start)
        print("Completed budget", cap, len(outputs), flush=True)
    results = validate(trials)
    p.c.save(DONE, spec, trials, checked)
    print("Qualified", {k: v[0]["qualified"] for k, v in results.items()}, flush=True)


def job():
    from campaign import Work

    return Work(
        "one-probe-deadlines",
        DONE,
        ("./vllm-run", "memory_watch.py", "dense_probe_limit.py"),
        (p.marker(p.TEACHER),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
