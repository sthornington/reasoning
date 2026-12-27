"""Test whether tool command vocabulary changes independent evidence use."""

import argparse
import asyncio
import subprocess

from binding import source
from dispatch_study import trained
from infer import path_for
from inquiry import write
from policy_public import marker, verify
from research_trial import DEFAULT_VERBS, OUT, Remote, assess, serve_engine
from width_study import SEEDS, read

TOOLS = (DEFAULT_VERBS, ("FIND", "LOOK"), ("GET", "NET"), ("A", "B"), ("B", "A"))
NAMES = ("teacher", source(SEEDS[0]), trained(SEEDS[0], "keys"))
ROOT = OUT / "command_names"


def config(name):
    return {
        "model": path_for(name).name if name == "teacher" else verify(name),
        "verbs": [list(x) for x in TOOLS],
        "snapshot": read(OUT / "teacher/independent.json")["digest"],
    }


def job(name):
    from campaign import Work

    needed = [OUT / "teacher/independent.json"]
    if name != "teacher":
        needed.append(marker(name))
    return Work(
        "commands-" + name,
        ROOT / name / "complete.json",
        (".local/research-tools/bin/python", "-u", "tool_names.py", name),
        tuple(needed),
    )


async def compare(engine, name, meta):
    from mcp_client import connect

    async with connect() as call:
        for a, b in TOOLS:
            await assess(
                engine,
                call,
                ROOT.relative_to(OUT) / name / (a + "_" + b),
                verbs=(a, b),
                snapshot=meta["snapshot"],
                include_staged=False,
            )


def run(name):
    folder = ROOT / name
    meta = config(name)
    path = folder / "setup.json"
    if path.exists() and read(path) != meta:
        raise ValueError("Changed evidence experiment")
    write(path, meta)
    run_session(name, meta, compare)
    validate(name)
    write(folder / "complete.json", meta)


def run_session(name, meta, study, *, command=None):
    cmd = command or (
        ["./vllm-run", "memory_watch.py", "tool_names.py", name, "--worker"]
        if name == "teacher"
        else ["./torch-run", "policy_public.py", name, "--worker"]
    )
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as process:
        remote = Remote(process)
        if remote.receive() != "READY":
            raise RuntimeError("Tool experiment worker unavailable")
        try:
            asyncio.run(study(remote, name, meta))
        finally:
            remote.send("END")
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError("Failed worker check")


def validate(name):
    folder = ROOT / name
    if read(folder / "setup.json") != config(name):
        raise RuntimeError("Wrong model or snapshot")
    reference = read(OUT / "teacher/independent.json")
    for a, b in TOOLS:
        for mode in ("independent", "supplied"):
            data = read(folder / (a + "_" + b) / (mode + ".json"))
            if [r["uid"] for r in data["rows"]] != [
                r["uid"] for r in reference["rows"]
            ] or any("first_action" not in r for r in data["rows"]):
                raise ValueError("Incomplete comparison")
            if (a, b) == DEFAULT_VERBS and data["digest"] != reference["digest"]:
                raise ValueError("Reference snapshot changed")


def report():
    from collections import Counter

    from followups import row, wins

    rows = []
    known = {}
    reference = {}
    repeat = []
    for name, title in zip(
        NAMES, ("120B direct", "2.45B source", "Mapped keys"), strict=True
    ):
        folder = ROOT / name
        # A shared worker may still be running the unrelated follow-ups.
        if not all(
            (folder / (a + "_" + b) / (mode + ".json")).is_file()
            for a, b in TOOLS
            for mode in ("independent", "supplied")
        ):
            continue
        validate(name)
        if (folder / "complete.json").exists() and read(
            folder / "complete.json"
        ) != config(name):
            raise RuntimeError("Source changed during tool comparison")
        for a, b in TOOLS:
            data = []
            for mode in ("independent", "supplied"):
                record = read(folder / (a + "_" + b) / (mode + ".json"))
                key = (a, b)
                if record["digest"] != known.setdefault(key, record["digest"]):
                    raise ValueError("Unmatched evidence")
                if len(record["rows"]) != 24:
                    raise ValueError("Incomplete tool comparison")
                data.append(record["rows"])
            actions, reading = data
            first = Counter(x["first_action"] for x in actions)
            if sum(first.values()) != 24:
                raise ValueError("Missing first actions")
            hit = wins(actions, paired=True)
            if name == "teacher":
                reference[key] = hit
                if key == DEFAULT_VERBS:
                    original = wins(read(OUT / "teacher/independent.json")["rows"])
                    rerun = wins(actions)
                    repeat = [
                        f"With the original words the teacher repeated {len(original & rerun)} of its {len(original)} prior successes and added {len(rerun - original)} on the same questions. The earlier trial remains the reference for the main tool test. These repeated trials cannot establish a general advantage for any command names.",
                        "",
                    ]
            rows.append(
                row(
                    title,
                    f"{a} / {b}",
                    first["facts"],
                    first["web"],
                    first["answer"],
                    24 - first["facts"] - first["web"] - first["answer"],
                    len(wins(actions)),
                    len(hit),
                    len(reference[key] - hit)
                    if key in reference and name != "teacher"
                    else "–",
                    len(wins(reading)),
                )
            )
    if not rows:
        return []
    return [
        "### Does shortening the commands help?",
        "",
        "These are repeated measurements on the same 24 questions. Each row changes the two lookup words everywhere in the instructions and the parser. All other rules, data and budgets remain fixed. FACT and WEB each occupy two tokens including the leading space in both tokenizers. FIND and LOOK are also two tokens each. GET, NET, A, B, YES and NO each use one. The substitution also changes lexical cues, so differences alone cannot identify a token length effect.",
        "",
        "The first four counts classify the first action. Other includes malformed and unfinished responses. Correct counts independent decisions and Pairs requires success for both comparisons. Miss counts pairs only the teacher solved. Read counts decisions given both sources. Missing comparisons await the teacher on the same vocabulary.",
        "",
        "| Model | Card / month words | Card | Month | Early answer | Other | Correct | Pairs | Miss | Read |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *repeat,
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=NAMES)
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if args.worker:
        from teach_large import LargeTeacher

        if args.name != "teacher":
            raise ValueError("Expected the teacher")
        import policy_budget
        import policy_cross
        from evidence_policy import ROOT as policy_root

        engine = LargeTeacher(context=1536, memory_fraction=0.695)
        serve_engine(engine)
        import dispatch_study

        if not (dispatch_study.ROOT / "teacher/complete.json").is_file():
            dispatch_study.run("teacher", engine)
        import dispatch_cues

        if not (dispatch_cues.HOME / "complete.json").is_file():
            dispatch_cues.run(engine)
        # Reuse the loaded weights for the other scheduled comparisons before switching modes.
        if (policy_root / "teacher/complete.json").is_file():
            if not (policy_cross.CROSS / "teacher/complete.json").is_file():
                policy_cross.run("teacher", teacher=engine)
            if not (policy_budget.OUT / "teacher/complete.json").is_file():
                policy_budget.run("teacher", teacher=engine)
    else:
        run(args.name)
