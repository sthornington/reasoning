"""Reopen a fitted checkpoint and reverse the correspondence between labels and meanings."""

import argparse
from functools import lru_cache

import interchange as task
import interchange_fit as fit
import pair_labels as labels
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import digest
from width_study import read

ARMS = {"initial": "Starting 2.45B", **labels.ARMS}


def changed(g):
    rows = []
    table = str.maketrans("AB", "BA")
    for r in g["rows"]:
        text, options = r["user"].rsplit("\n", 1)
        if g["letters"] != "AB" or not all(
            options.count(k + " = ") == 1 for k in ("A", "B")
        ):
            raise ValueError("Invalid response mapping")
        rows.append(
            {
                **r,
                "user": text + "\n" + options.translate(table),
                "gold": r["gold"].translate(table),
            }
        )
    return {**g, "rows": rows}


@lru_cache(None)
def queries():
    base = task.groups("fit")
    reverse = [changed(g) for g in base]
    questions = [r["user"] for g in base + reverse for r in g["rows"]]
    if len(questions) != len(set(questions)):
        raise ValueError("Repeated fit question")
    return {"as_trained": base, "reversed": reverse}


def marker(k):
    return task.BASE / "label-check" / (k + ".json")


def identity(k):
    if k == "initial":
        return task.SOURCE, task.spec("small")["source"]
    data = read(fit.record(k))
    fit.verify(k, data)
    return fit.name(k), data["model"]


def hits(k, data):
    if data["model"] != identity(k)[1] or data["questions"] != digest(queries()):
        raise ValueError("Changed checkpoint or questions")
    items = queries()
    wins = []
    for side, groups in items.items():
        _, bits = task.hits(data["answers"][side], groups)
        wins.append({j for j in range(len(groups)) if all(bits[4 * j : 4 * j + 4])})
    original, reversed_wins = wins
    target_hits = "–"
    if k != "initial":
        y = labels.labels(k, fit.donor(k))
        guesses = data["answers"]["as_trained"]
        target_hits = sum(
            all(
                done and reply.upper() == ("A" if s > 0 else "B")
                for (reply, _, done), s in zip(
                    guesses[j * 4 : j * 4 + 4], scores, strict=True
                )
            )
            for j, scores in enumerate(y)
        )
    return target_hits, len(original), len(reversed_wins), len(original & reversed_wins)


def run(k):
    name, fp = identity(k)
    engine, actual = load_checked(name)
    if fp != actual:
        raise ValueError("Wrong parameter fingerprint")
    out = {
        "model": fp,
        "questions": digest(queries()),
        "answers": {key: task.free(engine, g) for key, g in queries().items()},
    }
    if fingerprint(engine.model) != fp:
        raise ValueError("Changed parameters")
    print("Training and remapping", k, hits(k, out), flush=True)
    write(marker(k), out)


def jobs():
    from campaign import Work

    for k in ARMS:
        refs = (task.output("small"),) if k == "initial" else (fit.record(k),)
        yield Work(
            "paired-letter-check-" + k,
            marker(k),
            ("./torch-run", "pair_review.py", k),
            refs,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    run(p.parse_args().arm)
