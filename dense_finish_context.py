"""Vary only the wording and irrelevant cards after two successful calls."""

import sys
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import dense_place_trial as source
import dense_rebalance_teach as teach
import evidence_choice as evidence
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, n, parent = teach.t, source.cases.n, teach.parent
ROOT = n.ROOT / "finish-context-v2"
READY = ROOT / "inputs.json"
SCRIPT = "dense_finish_context.py"
FORMS = ("original", "sentence", "cards removed", "both")
GUIDED, WIDE = "guided-23", parent.KEY
FILES = GUIDED, WIDE
ORIGINAL, TEACHER = source.ORIGINAL, source.TEACHER
ARMS = (ORIGINAL, source.f.JOINT, source.f.OPEN, source.f.SHUFFLE, source.f.RESET)


def panels():
    return (t.e.g.t.task, t.e.g)


def cases():
    catalog = read(t.e.g.h.x.h.SNAPSHOT)
    for panel, module in enumerate(panels()):
        for pos, q in enumerate(module.panel()):
            if q["need"] != "both":
                continue
            calls = [("facts", q["name"]), ("web", q["month"])]
            if (
                q["name"] in q["others"]
                or len(q["others"]) != 2
                or q["threshold"] != 7.2
            ):
                raise ValueError("Incorrect distractors or threshold")
            system, user = module.render(q, calls, catalog)
            lines = user.splitlines()
            if lines[0] != q["q"] or not all("Catalog card" in s for s in lines[1:3]):
                raise ValueError("Missing extra cards")
            op = "at least" if q["above"] else "less than"
            sentence = f"Exhibit {q['name']}. Is the largest global earthquake magnitude in its sample month {op} {q['threshold']}?"
            for j, form in enumerate(FORMS):
                question = sentence if j % 2 else q["q"]
                others = [] if j >= 2 else q["others"]
                prompt = "\n".join([question, *lines[3 if j >= 2 else 1 :]])
                if (system, prompt) != module.render(
                    {**q, "q": question, "others": others}, calls, catalog
                ):
                    raise ValueError("Changed included evidence")
                scaled = Decimal(str(catalog[q["month"]]["magnitude"])) * 10
                if scaled != int(scaled):
                    raise ValueError("Unexpected precision")
                yield {
                    "system": system,
                    "user": prompt,
                    "form": form,
                    "panel": panel,
                    "pos": pos,
                    "uid": q["uid"],
                    "name": q["name"],
                    "month": q["month"],
                    "card": q["card"],
                    "value": int(scaled),
                    "above": q["above"],
                    "extra": bool(q["observation"]),
                    "gold": evidence.target(q, catalog),
                }


def cfg():
    return {
        "driver": checksum(Path(__file__)),
        "source": checksum(Path(source.cases.__file__)),
        "task": checksum(Path(source.__file__)),
        "score": checksum(Path(source.cases.boundary.__file__)),
        "examples": digest(list(cases())),
        "tokens": read(n.INPUTS)["digest"],
    }


def validate(data):
    questions = list(cases())
    if len(questions) != 384 or len({tuple(s) for s, y in data}) != 384:
        raise ValueError("Missing or repeated contexts")
    for q, (seq, label) in zip(questions, data, strict=True):
        if not (
            seq[:2] == [1, 17]
            and seq[-4:] == [34, 35, 6566, 1058]
            and 8 < len(seq) <= 512
            and all(type(v) is int and 0 <= v < 131072 for v in seq)
            and label == n.m.cases.WORDS[q["gold"]][0]
        ):
            raise ValueError("Different tokens")
    return data


def checked(path=READY):
    return validate(n.c.load(path, cfg()))


def assess(rows, limit):
    results = {
        v: {
            "submitted": set(),
            "yes": set(),
            "cited": set(),
            "solved": set(),
            "positive": set(),
        }
        for v in FORMS
    }
    for q, r in zip(cases(), rows, strict=True):
        key = q["panel"], q["name"], q["above"], q["extra"]
        choice, cited, ok = source.cases.score(q, r, limit)
        cur = results[q["form"]]
        for name, active in (
            ("submitted", choice),
            ("yes", choice == "YES"),
            ("cited", cited),
            ("solved", ok),
            ("positive", q["gold"] == "YES"),
        ):
            if active:
                cur[name].add(key)
    for hit in results.values():
        if len(hit["positive"]) != 48:
            raise ValueError("Missing affirmative comparison")
        hit["groups"] = {
            (a, b)
            for a, b, _, _ in hit["solved"]
            if all(
                (a, b, c, d) in hit["solved"]
                for c in (False, True)
                for d in (False, True)
            )
        }
    # The common runner prints the number of exhibits solved in all contexts.
    results["groups"] = set.intersection(*(v["groups"] for v in results.values()))
    return results


@lru_cache(maxsize=1)
def runner():
    trials = parent.isolated(source)
    before = teach.deploy.stages(23)[0]

    def base(k):
        return source.base if k == WIDE else before

    trials.base = SimpleNamespace(
        layout=lambda k, p: base(k).layout(k, p),
        marker=lambda k, p: base(k).marker(k, p),
    )
    trials.runner = lambda k: source.runner(k) if k == WIDE else teach.stages(23)[2]
    trials.cases = sys.modules[__name__]
    trials.SCRIPT = SCRIPT
    trials.RULES = ARMS
    trials.ARMS = {f"{k}-{arm}": (k, arm) for arm in ARMS for k in FILES}
    return trials


def jobs():
    from campaign import Work

    for s in runner().jobs():
        cmd = s.command
        if s.marker == READY:
            cmd = ("./torch-run", SCRIPT, "inputs")
        yield Work(
            s.key.replace("place-", "finish-context-", 1), s.marker, cmd, s.requires
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "inputs":
            builder = parent.isolated(source.cases)
            builder.READY, builder.ROOT = READY, ROOT
            builder.checked, builder.cfg, builder.cases = checked, cfg, cases
            builder.prepare()
        else:
            runner().experiment().run(sys.argv[1])
