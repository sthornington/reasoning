"""Measure copying of tool syntax versus filling the argument from the question."""

import argparse

from compact_transfer import models as compact
from condition_study import edited, source
from dispatch_study import trained
from inquiry import write
from policy_public import marker
from research_trial import OUT, SYSTEM, TOPICS, assess
from skills_probe import digest
from tool_names import config as shared
from tool_names import run_session
from width_study import SEEDS, read

ROOT = OUT / "slot_word"
SLOTS = ("Name", "Title", "Label")
FORMATS = {k: SYSTEM.replace("FACT Name", f"FACT {k}") for k in SLOTS}
FORMATS["Prose"] = SYSTEM.replace(
    "FACT Name retrieves an exhibit card from the local catalog. Use only the exhibit name.",
    "To retrieve an exhibit card from the local catalog, write FACT followed by only the exhibit name.",
)
NAMES = {"teacher": "120B direct"}
for seed in SEEDS:
    NAMES.update(compact(seed))
    NAMES.update(
        {
            source(seed): f"Reader · {seed}",
            trained(seed, "keys"): f"Lookup donor · {seed}",
            edited(seed, "graft"): f"Lookup transplant · {seed}",
            edited(seed, "placebo"): f"Random transplant · {seed}",
        }
    )


def config(name):
    info = shared(name)
    if set(TOPICS).intersection(SLOTS) or len(set(FORMATS.values())) != len(FORMATS):
        raise ValueError("Ambiguous placeholder")
    return {k: info[k] for k in ("model", "snapshot")} | {"templates": digest(FORMATS)}


async def compare(engine, name, meta):
    from mcp_client import connect

    async with connect() as call:
        for k, instructions in FORMATS.items():
            await assess(
                engine,
                call,
                ROOT.relative_to(OUT) / name / k,
                instructions=instructions,
                snapshot=meta["snapshot"],
                include_staged=False,
            )


def checked(name):
    ref = read(OUT / "teacher/independent.json")
    expected = [r["uid"] for r in ref["rows"]]
    if len(expected) != 24 or len(set(expected)) != 24:
        raise ValueError("Changed MCP set")
    rows = {}
    for k in FORMATS:
        for mode in ("independent", "supplied"):
            d = read(ROOT / name / k / (mode + ".json"))
            if [r["uid"] for r in d["rows"]] != expected:
                raise ValueError("Misaligned tools")
            if k == "Name" and d["digest"] != ref["digest"]:
                raise ValueError("Changed original snapshot")
            if mode == "independent" and any(
                r.get("slot") not in (*SLOTS, None) or "correct_prefix" not in r
                for r in d["rows"]
            ):
                raise ValueError("Missing argument diagnostics")
            rows[k, mode] = d
        if rows[k, "independent"]["digest"] != rows[k, "supplied"]["digest"]:
            raise ValueError("Different supplied report")
    return rows


def job(name):
    from campaign import Work

    deps = (OUT / "teacher/independent.json",)
    if name != "teacher":
        deps += (marker(name),)
    return Work(
        "slots-" + name,
        ROOT / name / "complete.json",
        (".local/research-tools/bin/python", "-u", "tool_slots.py", name),
        deps,
    )


def run(name):
    info = config(name)
    f = ROOT / name / "setup.json"
    if f.exists() and read(f) != info:
        raise ValueError("Different template experiment")
    write(f, info)
    run_session(name, info, compare)
    checked(name)
    write(ROOT / name / "complete.json", info)


def results():
    from followups import row, wins

    lines = []
    stable = []
    teachers = {}
    for name, title in NAMES.items():
        path = ROOT / name / "complete.json"
        if not path.exists():
            continue
        if read(path) != config(name):
            raise ValueError("Invalid tool experiment")
        data = checked(name)
        panels = {k: wins(data[k, "independent"]["rows"]) for k in FORMATS}
        core = set.intersection(*panels.values())
        stable.append(
            row(
                title,
                len(core),
                len(set.union(*panels.values())),
                len(panels["Name"] & panels["Prose"]),
                len(wins(data["Prose", "independent"]["rows"], paired=True)),
            )
        )
        original = data["Name", "independent"]["rows"]
        for k in FORMATS:
            key = k, "independent"
            rows = data[key]["rows"]
            hit = wins(rows)
            if name == "teacher":
                teachers[k] = data[key]["digest"], hit
            if k in teachers and data[key]["digest"] != teachers[k][0]:
                raise ValueError("Different teacher panel")
            lines.append(
                row(
                    title,
                    k,
                    *(sum(r["slot"] == s for r in rows) for s in SLOTS),
                    len(wins(rows, "correct_prefix")),
                    sum(r.get("issue") == "arity" for r in rows),
                    len(wins(rows, "facts")),
                    len(wins(rows, "web")),
                    len(hit),
                    len(wins(data[k, "supplied"]["rows"])),
                    len(teachers[k][1] - hit)
                    if k in teachers and name != "teacher"
                    else "–",
                    len(hit - wins(original)),
                    len(wins(original) - hit),
                )
            )
    if not lines:
        return []
    return [
        "### Does the model copy a placeholder?",
        "",
        "We rerun all 24 interactive tasks. The first three instructions change one word in the catalog command example. Prose describes the syntax without an example. Every version keeps the same questions, evidence, parser, tools and answer budget. These prompts were chosen after checking lookup errors, so this is an exploratory retest.",
        "",
        "Name, Title and Label count literal copies in the argument position. Prefix requires the correct command and exhibit name at the beginning. Fields counts commands with too few or too many fields. Card and Month count actual retrievals. Decide requires both and an exact grounded decision. Read supplies both records. Miss counts the direct teacher’s successful decisions lost under the same wording. Gains and losses compare decisions to the same model with Name.",
        "",
        "| Model | Wording | Name | Title | Label | Prefix | Fields | Card | Month | Decide | Read | Miss | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "Count the same successful decisions across all four descriptions, any of the four, or both the original and prose versions. The last column requires both sides of each threshold comparison to be correct with the prose description.",
        "",
        "| Model | All four / 24 | Any / 24 | Original and prose / 24 | Prose pairs / 12 |",
        "|---|---:|---:|---:|---:|",
        *stable,
        "",
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=NAMES)
    run(p.parse_args().name)
