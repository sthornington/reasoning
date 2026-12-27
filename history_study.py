"""Hold evidence fixed and change the visible action history before a second call."""

import argparse

from compact_transfer import model
from condition_study import edited
from extended_study import BATCH, LIMIT, configure
from host_snapshot import fingerprint
from inquiry import write
from reasoning_guard import Batched
from research_trial import CARDS, OUT, SYSTEM, TOPICS, action, cases
from route_transfer import load_checked
from skills_probe import digest
from tool_slots import NAMES, config
from tool_slots import ROOT as SLOT
from width_study import SEEDS, read

ROOT = OUT / "history"
MODES = {"direct": 24, "deliberating": LIMIT}
FRAMES = ("Card alone", "Acknowledged", "Exact call")


def students(seed):
    return (
        edited(seed, "graft"),
        *(model(seed, k) for k in ("joint", "mentor", "thin", "thinmentor")),
    )


def prompts(frame, source):
    if frame not in FRAMES:
        raise ValueError("Unknown history")
    result = []
    for q, r in zip(cases(), source, strict=True):
        card = CARDS[TOPICS.index(q["name"])]
        if (
            r["uid"] != q["uid"]
            or not r["facts"]
            or r["history"].splitlines()[:1] != [card]
        ):
            raise ValueError("The frozen MCP card changed")
        previous = {
            "Card alone": "",
            "Acknowledged": "Previous action completed.\n",
            "Exact call": f"Previous action completed (FACT {q['name']}).\n",
        }[frame]
        result.append((SYSTEM, q["q"] + "\n" + previous + card + "\nNext action?"))
    return result


def setup(name):
    meta = config(name)
    if read(SLOT / name / "complete.json") != meta:
        raise ValueError("Changed short reference")
    source = read(OUT / "teacher/independent.json")
    if source["digest"] != meta["snapshot"]:
        raise ValueError("Different MCP data")
    p = {k: prompts(k, source["rows"]) for k in FRAMES}
    return {**meta, "modes": MODES, "prompts": digest(p)}, p


def classify(q, response, limit):
    text, n, done = response
    if not 0 <= n <= limit:
        raise ValueError("Response exceeds budget")
    kind, key = action(text, done)
    if not done:
        return "cut"
    if kind == "facts":
        return "repeat" if key == q["name"] else "other card"
    if kind == "web":
        return "correct" if key == q["month"] else "other month"
    return "early" if kind == "answer" else "invalid"


def checked(d, meta, mode, frame):
    if d["meta"] != meta or d["mode"] != mode or d["frame"] != frame:
        raise ValueError("Unmatched intervention")
    for q, r in zip(cases(), d["rows"], strict=True):
        if r["uid"] != q["uid"] or r["outcome"] not in (
            "cut",
            "repeat",
            "other card",
            "other month",
            "correct",
            "early",
            "invalid",
        ):
            raise ValueError("Changed questions or outcomes")
    return d["rows"]


def path(name, mode, frame):
    return ROOT / name / (mode + "-" + str(FRAMES.index(frame)) + ".json")


def run(name):
    meta, orig = setup(name)
    if name == "teacher":
        from teach_large import LargeTeacher

        engine = LargeTeacher(context=1536, memory_fraction=0.695)
        runner = Batched(engine, 24)
        from eligibility import audit
        from eligibility import job as audit_job

        if not audit_job(name).marker.is_file():
            audit(name, engine)
    else:
        engine, fp = load_checked(name)
        if fp != meta["model"]:
            raise ValueError("Changed student")
        runner = Batched(engine, BATCH)
    for mode, limit in MODES.items():
        if mode == "deliberating":
            if name == "teacher":
                engine.thinking = True
            else:
                configure(engine)
        for frame in FRAMES:
            f = path(name, mode, frame)
            if not f.is_file():
                responses = runner.generate(orig[frame], limit)
                rows = [
                    {"uid": q["uid"], "outcome": classify(q, v, limit)}
                    for q, v in zip(cases(), responses, strict=True)
                ]
                write(f, {"meta": meta, "mode": mode, "frame": frame, "rows": rows})
            panel = checked(read(f), meta, mode, frame)
            print(
                name,
                mode,
                frame,
                sum(x["outcome"] == "correct" for x in panel),
                flush=True,
            )
    if name != "teacher" and fingerprint(engine.model) != fp:
        raise RuntimeError("History intervention changed weights")
    write(ROOT / name / "complete.json", meta)


def job(name):
    from campaign import Work

    driver = (
        ("./vllm-run", "memory_watch.py") if name == "teacher" else ("./torch-run",)
    )
    deps = [SLOT / name / "complete.json"]
    if name != "teacher":
        deps.append(ROOT / "teacher/complete.json")
    else:
        from thinking_tools import ROOT as THINK

        deps.append(THINK / "teacher/measured.json")
    return Work(
        "history-" + name,
        ROOT / name / "complete.json",
        (*driver, "history_study.py", name),
        tuple(deps),
    )


def results():
    from followups import row

    rows = []
    ref = {}
    for name in ("teacher", *(n for s in SEEDS for n in students(s))):
        marker = ROOT / name / "complete.json"
        if not marker.is_file():
            continue
        info, _ = setup(name)
        if read(marker) != info:
            raise ValueError("History setup changed")
        for mode in MODES:
            panels = {}
            for frame in FRAMES:
                panel = checked(read(path(name, mode, frame)), info, mode, frame)
                success = {r["uid"] for r in panel if r["outcome"] == "correct"}
                panels[frame] = success
                if name == "teacher":
                    ref[mode, frame] = success
                before = panels[FRAMES[0]]
                matched = panels.get(FRAMES[1], set())
                both = sum({f"{i}-0", f"{i}-1"} <= success for i in range(len(TOPICS)))
                rows.append(
                    row(
                        "120B" if name == "teacher" else NAMES[name],
                        mode,
                        frame,
                        len(success),
                        both,
                        *(
                            sum(x["outcome"] == k for x in panel)
                            for k in (
                                "repeat",
                                "other card",
                                "other month",
                                "early",
                                "invalid",
                                "cut",
                            )
                        ),
                        len(success - before),
                        len(before - success),
                        len(success - matched) if frame == FRAMES[2] else "–",
                        len(matched - success) if frame == FRAMES[2] else "–",
                        len(ref[mode, frame] - success) if name != "teacher" else "–",
                    )
                )
    if not rows:
        return []
    return [
        "### Can the model move on after a successful lookup?",
        "",
        "This reading control supplies the same first card from the frozen MCP record on all 24 tasks. Card alone reproduces the second prompt after a valid lookup. Acknowledged adds a statement that the previous action completed. Exact call also names that action and its argument. No condition tells the model which action to take next. We score its next command without executing it. This separates command selection from reaching the second step unaided.",
        "",
        "Direct allows 24 tokens. Deliberating allows 768 and changes the generation mode. Pairs require the correct command for both thresholds. Early is an answer before retrieval. Gained and Lost compare to the card alone. The next two columns compare the exact call to an acknowledgement. Miss counts teacher successes lost in the same condition.",
        "",
        "| Model | Mode | History | Exact | Pairs | Repeat | Wrong card | Wrong month | Early | Invalid | Cut | Gained | Lost | Over acknowledgement | Lost to acknowledgement | Miss |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "name", choices=["teacher", *(n for seed in SEEDS for n in students(seed))]
    )
    run(p.parse_args().name)
