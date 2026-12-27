"""Compare equal deliberation caps on exactly the same interactive research tasks."""

import argparse
from statistics import mean

from compact_transfer import DISTILL, PATH_EDITS
from compact_transfer import model as compact
from condition_study import edited, source
from extended_study import BATCH, LIMIT, configure
from host_snapshot import fingerprint
from inquiry import write
from reasoning_guard import Batched
from research_trial import OUT, assess, serve_engine
from route_transfer import load_checked
from tool_names import run_session
from tool_slots import FORMATS, NAMES
from tool_slots import ROOT as SHORT
from tool_slots import checked as direct
from tool_slots import config as template
from width_study import SEEDS, read

ROOT = OUT / "thinking_tools"
WORDS = ("Name", "Prose")


def students(seed):
    return (
        source(seed),
        edited(seed, "graft"),
        edited(seed, "placebo"),
        compact(seed, "joint"),
        compact(seed, "thin"),
        compact(seed, "protect"),
        compact(seed, "nearzero"),
        compact(seed, "sitecontrol"),
        *(compact(seed, k) for k in DISTILL),
        *(compact(seed, k) for k in PATH_EDITS),
    )


def config(name):
    return {**template(name), "cap": LIMIT, "words": list(WORDS)}


def validate(data, baseline, mode):
    if (
        data["limit"] != LIMIT
        or data["digest"] != baseline["digest"]
        or [r["uid"] for r in data["rows"]] != [r["uid"] for r in baseline["rows"]]
    ):
        raise ValueError("Different questions or sources")
    for r in data["rows"]:
        if not 1 <= len(r["lengths"]) <= (1 if mode == "supplied" else 3) or any(
            n < 0 or n > LIMIT for n in r["lengths"]
        ):
            raise ValueError("Budget violation")


def checked(name):
    baseline = direct(name)
    panels = {}
    for word in WORDS:
        for mode in ("independent", "supplied"):
            data = read(ROOT / name / word / (mode + ".json"))
            validate(data, baseline[word, mode], mode)
            panels[word, mode] = data
    return panels


async def compare(engine, name, meta):
    from mcp_client import connect

    async with connect() as call:
        for key in WORDS:
            await assess(
                engine,
                call,
                ROOT.relative_to(OUT) / name / key,
                instructions=FORMATS[key],
                snapshot=meta["snapshot"],
                include_staged=False,
                response_limit=LIMIT,
            )
    checked(name)
    # A teacher session continues with the offline tests after the pipe closes.
    # Publish only complete tool panels while those separate jobs are running.
    write(ROOT / name / "measured.json", meta)


def worker(name, follow=False):
    if name == "teacher":
        from teach_large import LargeTeacher

        engine = LargeTeacher(context=1536, memory_fraction=0.695)
        engine.thinking = True
        size = 24
    else:
        engine, fp = load_checked(name)
        if fp != config(name)["model"]:
            raise RuntimeError("Wrong model")
        configure(engine)
        size = BATCH
    serve_engine(Batched(engine, size))
    if name != "teacher":
        if fingerprint(engine.model) != fp:
            raise RuntimeError("Changed weights")
    elif follow:
        from condition_study import ROOT as CONDITION
        from condition_study import teacher

        engine.thinking = False
        if not (CONDITION / "teacher/complete.json").is_file():
            teacher(engine)


def run(name, follow=False):
    info = config(name)
    f = ROOT / name / "setup.json"
    if read(SHORT / name / "complete.json") != template(name) or (
        f.is_file() and read(f) != info
    ):
        raise ValueError("Incompatible direct baseline")
    write(f, info)
    driver = ["./vllm-run", "memory_watch.py"] if name == "teacher" else ["./torch-run"]
    cmd = driver + ["thinking_tools.py", name, "--worker"]
    if follow:
        cmd.append("--follow")
    run_session(name, info, compare, command=cmd)
    checked(name)
    write(ROOT / name / "complete.json", info)


def job(name):
    from campaign import Work

    deps = (SHORT / name / "complete.json",)
    flags = ()
    if name == "teacher":
        flags = ("--follow",)
    else:
        deps += (ROOT / "teacher/complete.json",)
    return Work(
        "think-tools-" + name,
        ROOT / name / "complete.json",
        (".local/research-tools/bin/python", "-u", "thinking_tools.py", name, *flags),
        deps,
    )


def repeats(r):
    from research_mcp import CARDS

    lines = r["history"].splitlines()
    return r["facts"] and len(lines) == 2 and lines[0] == lines[1] and lines[0] in CARDS


def transitions():
    from followups import row, wins

    lines = []
    for name in ("teacher", *(n for seed in SEEDS for n in students(seed))):
        folder = ROOT / name
        marker = folder / ("setup.json" if name == "teacher" else "complete.json")
        if not marker.is_file():
            continue
        if read(marker) != config(name):
            raise ValueError("Changed action audit")
        baseline = direct(name)
        for word in WORDS:
            path = folder / word / "independent.json"
            if not path.is_file():
                continue
            active = read(path)
            validate(active, baseline[word, "independent"], "independent")
            for tag, items in (
                ("Direct", baseline[word, "independent"]),
                ("Deliberating", active),
            ):
                a = items["rows"]
                lines.append(
                    row(
                        "120B" if name == "teacher" else NAMES[name],
                        word,
                        tag,
                        sum(r.get("first_action") == "malformed" for r in a),
                        len(wins(a, "facts")),
                        sum(repeats(r) for r in a),
                        len(wins(a, "web")),
                        len(wins(a)),
                        len(wins(a, paired=True)),
                        sum(not r["done"] for r in a),
                    )
                )
    if not lines:
        return []
    return [
        "### Where do interactive tool calls break down?",
        "",
        "Each row tracks 24 complete trials under the same three-action rule. Direct allows 24 tokens per action. Deliberating enables thinking with a 768-token limit. A malformed first action uses a recognized command with invalid syntax or argument. Repeat counts two identical returns of the requested catalog card. This spends both available calls. The model sees the returned records at each step. A pair requires both threshold directions to be correct. Cut counts unfinished responses. Individual panels appear as they finish, with the separate reading comparisons below once both templates are complete.",
        "",
        "| Model | Template | Mode | Malformed first | Card | Repeat | Month | Exact | Pairs | Cut |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def results():
    from history_study import results as history_results

    return transitions() + complete_results() + history_results()


def complete_results():
    from followups import row, wins

    lines = []
    readings = []
    refs = {}
    for name in ("teacher", *(n for seed in SEEDS for n in students(seed))):
        marker = (
            ROOT / name / ("measured.json" if name == "teacher" else "complete.json")
        )
        if not marker.exists():
            continue
        if read(marker) != config(name):
            raise ValueError("Changed deliberation setup")
        base, measured = direct(name), checked(name)
        for word in WORDS:
            long = measured[word, "independent"]
            actions = long["rows"]
            hits = wins(actions)
            before = wins(base[word, "independent"]["rows"])
            reading = wins(measured[word, "supplied"]["rows"])
            prior = wins(base[word, "supplied"]["rows"])
            readings.append(
                row(
                    "120B" if name == "teacher" else NAMES[name],
                    word,
                    len(prior),
                    len(wins(base[word, "supplied"]["rows"], paired=True)),
                    len(reading),
                    len(wins(measured[word, "supplied"]["rows"], paired=True)),
                    len(reading - prior),
                    len(prior - reading),
                    len(reading - hits),
                    len(hits - reading),
                )
            )
            if name == "teacher":
                refs[word] = (long["digest"], hits, reading)
            if refs[word][0] != long["digest"]:
                raise ValueError("Different source snapshot")
            lines.append(
                row(
                    "120B" if name == "teacher" else NAMES[name],
                    word,
                    len(before),
                    len(wins(actions, "facts")),
                    len(wins(actions, "web")),
                    len(hits),
                    len(wins(actions, paired=True)),
                    len(hits - before),
                    len(before - hits),
                    len(refs[word][1] - hits) if name != "teacher" else "–",
                    len(reading),
                    len(refs[word][2] - reading) if name != "teacher" else "–",
                    sum(not r["done"] for r in actions),
                    f"{mean(sum(r['lengths']) for r in actions):.0f}",
                )
            )
    if not lines:
        return []
    return [
        "### Does deliberation help with actual tool calls?",
        "",
        "We rerun the original example and prose instructions on the same 24 research tasks, with the same server, evidence, parser and three-action limit. Direct allows 24 tokens per response. The remaining scores use deliberation with 768 per response. Gains and losses compare decisions with each model’s own direct result. Miss and Read miss count the deliberating teacher’s correct decisions lost with and without retrieval, respectively. Pairs require both threshold variants. Cut counts incomplete interactive cases. Tokens averages all generated tokens per independent task, including intermediate calls.",
        "",
        "| Model | Template | Direct | Card | Month | Decide | Pairs | Gained | Lost | Miss | Read | Read miss | Cut | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "### What changes when both records are supplied?",
        "",
        "Each model receives both records in the prompt and makes one decision. Gained and Lost compare deliberating to direct reading. Read only and Interactive only compare reading to interactive search under deliberation. They count differences in decisions on the identical questions.",
        "",
        "| Model | Template | Direct | Direct pairs | Deliberating | Deliberating pairs | Gained | Lost | Read only | Interactive only |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *readings,
        "",
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "name", choices=["teacher", *(n for s in SEEDS for n in students(s))]
    )
    p.add_argument("--worker", action="store_true")
    p.add_argument("--follow", action="store_true")
    options = p.parse_args()
    (worker if options.worker else run)(options.name, options.follow)
