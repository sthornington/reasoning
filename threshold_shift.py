"""Change the numeric cutoff with identical research tools and evidence."""

import argparse
import asyncio

import order_deploy as deploy
import research_trial as base
import route_interactive as tools
from binding_portable import BINS, checksum
from evaluate_gguf import check_template
from followups import row, wins
from inquiry import write
from mac_core import server
from skills_probe import LAB, digest
from tool_names import run_session
from width_study import read

ROOT = base.OUT / "threshold-replay"
NAMES = {**deploy.TITLES, "teacher": "120B direct"}
CUTS = (6.5, 7.5)
FORMS = (tools.STANDARD, "Compact-plain")
MODES = ("independent", "supplied")


def marker(arm):
    return ROOT / arm / "complete.json"


def config(arm):
    if arm not in NAMES:
        raise ValueError("Unknown model")
    reference = tools.setup("teacher")
    if arm == "teacher":
        fp = reference["model"]
    else:
        info = deploy.pr.export_info(deploy.NAMES[arm], deploy.FMT)
        if read(deploy.marker(arm, deploy.FMT))["spec"]["weights"] != info:
            raise ValueError("Changed model")
        fp = info["sha256"]
    return {
        "snapshot": reference["snapshot"],
        "model": fp,
        "instructions": {k: tools.instructions()[k] for k in FORMS},
        "cutoffs": list(CUTS),
        "tasks": digest([list(base.cases(t)) for t in CUTS]),
        "limit": 24,
    }


async def exercise(engine, arm, meta):
    from mcp_client import connect

    async with connect() as call:
        catalog = {k: await call("peak_event", month=k) for k in base.MONTHS.values()}
        if (
            digest([list(base.cases()), catalog, base.CARDS, base.SYSTEM])
            != meta["snapshot"]
        ):
            raise ValueError("Changed catalog before replay")
        for k in FORMS:
            for cut in CUTS:
                await base.assess(
                    engine,
                    call,
                    ROOT.relative_to(base.OUT) / arm / k / str(cut),
                    instructions=meta["instructions"][k],
                    snapshot=meta["snapshot"],
                    cutoff=cut,
                    include_staged=False,
                )
        write(ROOT / arm / "catalog.json", catalog)


def recover(arm, meta):
    catalog = read(ROOT / arm / "catalog.json")
    if (
        meta != config(arm)
        or digest([list(base.cases()), catalog, base.CARDS, base.SYSTEM])
        != meta["snapshot"]
    ):
        raise ValueError("Reference does not match the original evidence")
    records = {}
    for k in FORMS:
        for cut in CUTS:
            items = list(base.cases(cut))
            panel = digest([items, catalog, base.CARDS, meta["instructions"][k]])
            for mode in MODES:
                data = read(ROOT / arm / k / str(cut) / (mode + ".json"))
                rows = data["rows"]
                if (
                    data["digest"] != panel
                    or data.get("limit", 24) != 24
                    or [r["uid"] for r in rows] != [q["uid"] for q in items]
                ):
                    raise ValueError("Unmatched items or evidence")
                for r in rows:
                    if (
                        not all(
                            type(r[v]) is bool
                            for v in ("done", "facts", "web", "correct")
                        )
                        or (
                            r["correct"] and not (r["done"] and r["facts"] and r["web"])
                        )
                        or (mode == "supplied" and not (r["facts"] and r["web"]))
                    ):
                        raise ValueError("Invalid tool trajectory")
                records[k, cut, mode] = rows
    return records


def run(arm):
    meta = config(arm)
    plan = ROOT / arm / "plan.json"
    if plan.exists() and read(plan) != meta:
        raise ValueError("Different replay")
    write(plan, meta)
    if arm == "teacher":
        run_session(
            arm,
            meta,
            exercise,
            command=[
                "./vllm-run",
                "memory_watch.py",
                "route_interactive.py",
                "teacher",
                "--worker",
            ],
        )
    else:
        file = LAB / deploy.NAMES[arm] / "portable" / (deploy.FMT + ".gguf")
        if checksum(file) != meta["model"]:
            raise ValueError("Wrong weights")
        with (
            (ROOT / arm / "server.log").open("w") as stream,
            server(
                file, str(BINS / "llama-server"), slots=deploy.SLOTS, log=stream
            ) as engine,
        ):
            check_template(engine)
            asyncio.run(exercise(engine, arm, meta))
        if checksum(file) != meta["model"]:
            raise ValueError("Model changed")
    data = recover(arm, meta)
    write(marker(arm), {"spec": meta, "responses": digest(data)})
    print(arm, "verified", len(data), "panels", flush=True)


def jobs():
    from campaign import Work

    for arm in NAMES:
        prefix = (".local/research-tools/bin/python", "-u")
        if arm == "teacher":
            deps = (tools.done("teacher"),)
        else:
            prefix = ("flock", ".local/gpu.lock", *prefix, "memory_watch.py")
            deps = (tools.done("teacher"), deploy.marker(arm, deploy.FMT))
        yield Work(
            "threshold-replay-" + arm,
            marker(arm),
            (*prefix, "threshold_shift.py", arm),
            deps,
        )


def counts(records, key, mode):
    by_cut = [records[key, t, mode] for t in CUTS]
    pairs = [wins(rows, paired=True) for rows in by_cut]
    both = [{r["uid"] for r in rows if r["facts"] and r["web"]} for rows in by_cut]
    fetched = {str(i) for i in range(12) if {f"{i}-0", f"{i}-1"} <= both[0] & both[1]}
    return [len(wins(r)) for r in by_cut], fetched, pairs[0] & pairs[1]


def results():
    records = {}
    for arm in NAMES:
        if marker(arm).is_file():
            meta = read(ROOT / arm / "plan.json")
            records[arm] = recover(arm, meta)
            if read(marker(arm)) != {"spec": meta, "responses": digest(records[arm])}:
                raise ValueError("Different threshold answers")
    if not records:
        return []
    catalog = read(ROOT / next(iter(records)) / "catalog.json")
    crossing = {
        str(i)
        for i, k in enumerate(base.MONTHS.values())
        if CUTS[0] <= catalog[k]["magnitude"] < CUTS[1]
    }
    rows = []
    for key in FORMS:
        teacher = (
            counts(records["teacher"], key, "independent")[2]
            if "teacher" in records
            else None
        )
        for k, rec in records.items():
            solved, fetched, complete = counts(rec, key, "independent")
            _, _, reading = counts(rec, key, "supplied")
            rows.append(
                row(
                    NAMES[k],
                    "Original +" if key == tools.STANDARD else "Compact",
                    *solved,
                    len(fetched),
                    len(complete),
                    len(complete & crossing),
                    len(complete - crossing),
                    len(teacher - complete) if teacher is not None else "–",
                    len(reading),
                )
            )
    return [
        "### Does the decision follow a changed cutoff?",
        "",
        "We selected two wordings after inspecting the first 24 decisions. Repeat the independent and supplied-evidence studies with cutoffs of 6.5 and 7.5, keeping both the catalog and USGS sources fixed. Each exhibit has opposite comparisons at each cutoff. All four must succeed with exact citations to count as complete. Fetched requires both records in all four attempts. Lost counts complete exhibits solved by the teacher but missed by the student under that wording. The exhibits recur across rows.",
        "",
        f"| Model | Wording | 6.5 /24 | 7.5 /24 | Fetched /12 | Complete /12 | Cross /{len(crossing)} | Stable /{12 - len(crossing)} | Lost | Reading /12 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("arm", choices=NAMES)
    run(a.parse_args().arm)
