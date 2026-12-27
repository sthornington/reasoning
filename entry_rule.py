"""Recheck the provisional threshold questions with explicitly exhaustive rules."""

import argparse
import re
from functools import lru_cache

import interchange as t
import interchange_fit as fit
from followups import row
from inquiry import write
from route_transfer import load_checked
from skills_probe import digest, load_engine
from width_study import read

ROLES = {"dense": "14B", "small": "2.45B", "teacher": "120B direct", **fit.EXPLICIT}
FORMS = {"explicit": "below", "reverse": "at least"}


@lru_cache(None)
def groups(form):
    result = []
    for item in t.groups("test"):
        if item["kind"] != "rule":
            continue
        rows = []
        for r in item["rows"]:
            text = r["user"]
            prefix, cutoff, tail = re.split(
                r"Only badges numbered below (\d+) unlock this door\.", text
            )
            user = f"{prefix}The door opens if and only if the badge number is {FORMS[form]} {cutoff}.{tail}"
            options = item["letters"]
            goal = (
                r["gold"]
                if form == "explicit"
                else options[1 - options.index(r["gold"])]
            )
            rows.append({**r, "user": user, "gold": goal})
        result.append({**item, "rows": rows})
    if len(result) != 64:
        raise ValueError("Expected 32 matched groups and their relabelings")
    return result


def marker(key):
    return t.BASE / "entry" / (key + ".json")


def reference(key):
    if key in fit.EXPLICIT:
        result = read(fit.record(key))
        fit.verify(key, result)
        return result["model"], result["answers"]
    d = t.checked(key)
    return d["spec"]["source"], d["answers"]


def analyze(key, record):
    fp, original = reference(key)
    if (
        record["model"] != fp
        or record["forms"] != digest([groups(k) for k in FORMS])
        or record["source"] != digest(original)
        or set(record["answers"]) != set(FORMS)
    ):
        raise ValueError("Changed reference or reformulation")
    prior = t.hits(original)[1]
    prior = [
        v for i, v in enumerate(prior) if t.groups("test")[i // 4]["kind"] == "rule"
    ]

    def both(bits):
        if len(bits) != 256:
            raise ValueError("Wrong entry case count")
        return {
            i
            for i in range(32)
            if all(bits[4 * i + j] for j in (0, 1, 2, 3, 128, 129, 130, 131))
        }

    scores = [(sum(prior), both(prior))]
    for form in FORMS:
        bits = t.hits(record["answers"][form], groups(form))[1]
        scores.append((sum(bits), both(bits)))
    return [
        *[x[0] for x in scores],
        *[len(x[1]) for x in scores],
        len(scores[1][1] & scores[2][1]),
    ]


def run(key, engine=None):
    fp, original = reference(key)
    if engine is None:
        if key == "teacher":
            from teach_large import LargeTeacher

            engine = LargeTeacher(context=1536, memory_fraction=0.695)
        elif key == "dense":
            engine = load_engine(key)
        else:
            engine, actual = load_checked(t.SOURCE if key == "small" else fit.name(key))
            if actual != fp:
                raise ValueError("Changed weights")
    result = {
        "model": fp,
        "source": digest(original),
        "forms": digest([groups(k) for k in FORMS]),
        "answers": {k: t.free(engine, groups(k)) for k in FORMS},
    }
    print("Explicit rules", key, analyze(key, result), flush=True)
    write(marker(key), result)
    if key in ("dense", "teacher"):
        # Reuse the loaded reference. Each panel has its own recovery marker.
        import order_transfer

        order_transfer.run(key, engine)


def job(key):
    from campaign import Work

    command = (
        ("./vllm-run", "memory_watch.py") if key == "teacher" else ("./torch-run",)
    )
    return Work(
        "entry-" + key,
        marker(key),
        (*command, "entry_rule.py", key),
        (fit.record(key) if key in fit.EXPLICIT else t.output(key),),
    )


def results():
    rows = []
    for k, title in ROLES.items():
        if marker(k).exists():
            rows.append(row(title, *analyze(k, read(marker(k)))))
    if not rows:
        return []
    return [
        "### What if the access rule is explicit in both directions?",
        "",
        "The first wording specifies a necessary condition without explicitly making it sufficient. That makes the original score provisional. After observing zero complete groups for the 14B model we repeated the same cases with an explicit if and only if rule, then reversed the inequality. The expected answer must switch on every reversal. The first three columns count correct replies out of 256. The next three count groups with all eight answers correct out of 32. Both requires success on both explicit rules. These are follow-ups on existing cases.",
        "",
        "| Model | Original | Below | At least | Original groups | Below groups | At least groups | Both |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    run(parser.parse_args().role)
