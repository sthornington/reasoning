"""Run two local 120B references with identical sequential decisions and sealed feedback."""

import sys
from functools import cache
from pathlib import Path
from time import monotonic

import dense_three_blind_panel as panel
import dense_three_render as fit
import infer
import teach_large
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "independent"
DIRECT, LONG = MODES = ("direct", "deliberating")
BATCH = 24
STORE = fit.plan.STORE


def marker(m):
    if m not in MODES:
        raise ValueError("Unknown teacher policy")
    return ROOT / (m + ".json")


def limit(m):
    return 24 if m == DIRECT else 768


def config(m):
    return {
        "driver": checksum(SCRIPT),
        "panel": checksum(panel.SCRIPT),
        "cases": digest(panel.panel()),
        "sources": [checksum(Path(z.__file__)) for z in (infer, teach_large)],
        "teacher": infer.path_for("teacher").name,
        "budget": limit(m),
        "mode": m,
        "freeze": read(fit.READY)["digest"],
        "batch": BATCH,
        "context": 1024,
    }


def replies(rows, prompts, budget, complete=True):
    if len(rows) > len(prompts) or (complete and len(rows) != len(prompts)):
        raise ValueError("Missing or excess replies")
    result = []
    for (key, text, n, stop), prompt in zip(rows, prompts[: len(rows)], strict=True):
        if (
            key != digest(prompt)
            or not isinstance(text, str)
            or not isinstance(stop, bool)
            or not 0 < n <= budget
        ):
            raise ValueError("Unmatched request")
        result.append((text, n, stop))
    return result


def validate(m, doc, complete):
    if set(doc) != {"opening", "follow", "seconds"} or any(
        not 0 < t < 7200 for t in doc["seconds"]
    ):
        raise ValueError("Malformed run")
    count = sum((len(doc[k]) + BATCH - 1) // BATCH for k in ("opening", "follow"))
    if len(doc["seconds"]) != count:
        raise ValueError("Unaccounted timing")
    cases = panel.panel()
    first = panel.first(cases)
    a = replies(doc["opening"], first, limit(m), complete)
    if len(a) != len(first):
        if doc["follow"]:
            raise ValueError("Premature observation")
        return
    rest = panel.advance(cases, a)
    b = replies(doc["follow"], rest, limit(m), complete)
    if len(b) == len(rest):
        return panel.score(cases, a, b), a, b, sum(doc["seconds"])


@cache
def checked(m, file=None):
    return validate(m, STORE.load(file or marker(m), config(m)), True)


def run(m, model):
    dest = marker(m)
    if dest.is_file():
        return checked(m)
    cfg = config(m)
    part = dest.with_suffix(".progress")

    def partial(path):
        d = STORE.load(path, cfg)
        validate(m, d, False)
        return d

    doc = (
        partial(part)
        if part.is_file()
        else {"opening": [], "follow": [], "seconds": []}
    )
    cases = panel.panel()
    prompts = panel.first(cases)
    model.thinking = m == LONG
    for phase in ("opening", "follow"):
        if phase == "follow":
            answers = replies(doc["opening"], prompts, limit(m))
            prompts = panel.advance(cases, answers)
        rows = doc[phase]
        for i in range(len(rows), len(prompts), BATCH):
            group = prompts[i : i + BATCH]
            t = monotonic()
            output = model.generate(group, limit(m))
            doc["seconds"].append(monotonic() - t)
            rows.extend(
                [
                    [digest(key), *answer]
                    for key, answer in zip(group, output, strict=True)
                ]
            )
            STORE.save(part, cfg, doc, partial)
            print(
                "Verified independent teacher",
                m,
                phase,
                len(rows),
                len(prompts),
                flush=True,
            )
    checked(m, part)
    part.replace(dest)


def job():
    from campaign import Work

    return Work(
        "blind-teacher",
        marker(LONG),
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        (
            fit.READY,
            fit.marker("joint64", fit.RESET),
            fit.marker("single64", fit.RESET),
        ),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] != ["teacher"]:
            raise ValueError("Unknown task")
        ROOT.mkdir(exist_ok=True, parents=True)
        model = teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
        for m in MODES:
            run(m, model)
