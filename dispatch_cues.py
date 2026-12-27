"""Factor the teacher's training prompt without exposing the evaluation panel."""

from dataclasses import replace

from dispatch_study import ACTIONS, ROOT, examples, first_ids, protocol, teacher_scores
from infer import path_for
from inquiry import write
from skills_probe import digest
from width_study import read

FORMS = ("repeat", "query", "records", "both")
HOME = ROOT / "teacher" / "cues"


def prompts(form):
    if form not in FORMS:
        raise ValueError("Unknown cue")
    data = []
    for q in examples("fit"):
        ask, *records, end = q.user.splitlines()
        if form in ("query", "both"):
            name, condition = ask.removeprefix("Gauge ").split(". Is its wind speed ")
            ask = f"Look up the wind speed for the gauge named {name}. Decide if the speed is {condition}"
        if form in ("records", "both"):
            records = [
                f"{tool} result — {line}" for tool, line in zip(ACTIONS[:2], records)
            ]
        data.append(replace(q, user="\n".join((ask, *records, end))))
    return data


def signature(form):
    return digest((protocol("fit"), prompts(form)))


def checked(form):
    guide = read(HOME / (form + ".json"))
    ref = read(ROOT / "teacher/supervision.json")
    if (
        guide["protocol"] != signature(form)
        or guide["model"] != path_for("teacher").name
        or guide["ids"] != ref["ids"]
        or [r["uid"] for r in guide["rows"]] != [q.uid for q in examples("fit")]
    ):
        raise ValueError("Changed teacher prompt comparison")
    return guide


def run(engine=None):
    from teach_large import LargeTeacher

    if engine is None:
        engine = LargeTeacher(context=1536, memory_fraction=0.695)
    if engine.thinking:
        raise ValueError("Use direct mode")
    records = {}
    for form in FORMS:
        path = HOME / (form + ".json")
        if not path.exists():
            print("Teacher prompt", form, flush=True)
            record = teacher_scores(engine, prompts(form), signature(form))
            write(path, record)
        record = checked(form)
        if record["ids"] != first_ids(engine.tok):
            raise RuntimeError("Teacher vocabulary changed")
        records[form] = digest(record)
    write(HOME / "complete.json", records)


def job():
    from campaign import Work

    return Work(
        "dispatch-cues",
        HOME / "complete.json",
        ("./vllm-run", "memory_watch.py", "dispatch_cues.py"),
        (ROOT / "teacher/complete.json",),
    )


def summary():
    path = HOME / "complete.json"
    if not path.exists():
        return []
    marker = read(path)
    docs = {"original": read(ROOT / "teacher/supervision.json")}
    for form in FORMS:
        guide = checked(form)
        if digest(guide) != marker[form]:
            raise ValueError("Changed teacher score file")
        docs[form] = guide
    hits, rows = {}, []
    for form, guide in docs.items():
        qs = examples("fit")
        hits[form] = [
            r["first"] == guide["ids"][ACTIONS.index(q.gold.split()[0])]
            for q, r in zip(qs, guide["rows"], strict=True)
        ]
        by_action = [
            sum(
                h for q, h in zip(qs, hits[form], strict=True) if q.gold.split()[0] == a
            )
            for a in ACTIONS
        ]
        families = sum(all(hits[form][i : i + 8]) for i in range(0, len(qs), 8))
        base = hits.get("repeat", hits["original"])
        gained = sum(b and not a for a, b in zip(base, hits[form], strict=True))
        lost = sum(a and not b for a, b in zip(base, hits[form], strict=True))
        rows.append(
            "| "
            + form.title()
            + " | "
            + " | ".join(
                map(
                    str,
                    [*by_action, families, gained, lost]
                    if form != "original"
                    else [*by_action, families, "–", "–"],
                )
            )
            + " |"
        )
    return [
        "### Does the teacher recognize the required action on the same cases?",
        "",
        "These 384 training prompts keep each gauge, date, measurement, threshold, comparison and answer fixed. Repeat reruns the original wording in the new session. Query makes the request explicit. Records labels each received record by its tool. Both makes both changes. Each action has 96 trials. Families require all eight initial tokens. Gains and losses count individual prompts against Repeat. Only the first token is checked here.",
        "",
        "| Wording | FACT | WEB | YES | NO | Families / 48 | Gained | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    run()
