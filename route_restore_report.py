"""Compare complete command likelihood with generated actions after the frozen edits."""

from math import isfinite
from statistics import mean

import policy_public as public
import route_restore as r
from depth_fit import sample_name
from followups import row, wins
from infer import path_for
from relay_study import check, path
from route_suffix import WORDS
from route_suffix import checked as suffix_checked
from suffix_report import scores


def likelihood_tables(locked, rep):
    mapping = []
    trials = []
    for key in r.SITES:
        discovery = r.means(locked["effects"][key], r.COUNT["fit"])
        effects = [f"{v:+.3f}" for v in discovery]
        if key in rep["singles"]:
            repeated = r.means(rep["singles"][key], r.COUNT["replicate"])
            effects.extend(f"{v:+.3f}" for v in repeated)
        else:
            effects.extend(["–"] * 4)
        mapping.append(row(key, *effects))
    for arm, title in r.ARMS.items():
        sites = locked["arms"][arm]
        pair = rep["joint"][arm]
        a, b = (rep["singles"][s] for s in sites)
        effect = r.means(pair, r.COUNT["replicate"])
        combined = mean(
            (p[0] + p[1] - x[0] - x[1] - y[0] - y[1]) / 2
            for p, x, y in zip(pair, a, b, strict=True)
        )
        trials.append(
            row(title, *sites, *(f"{v:+.3f}" for v in effect), f"{combined:+.3f}")
        )
    return [
        "At each query (q) or value (v) projection, apply the starting weight to the edited model’s current input. Positive numbers mean the full correct continuation became more likely, including its final end token. Units are nats per response. The first four changes use 12 families. The last four use 16 separate families for the selected and control sites.",
        "",
        "| Site | FACT | WEB | Reading | Route | FACT again | WEB again | Reading again | Route again |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *mapping,
        "",
        "Apply the two changes together on the second panel. Interaction measures how much the mean change for the two lookup commands exceeds the sum of the separate interventions. Each joint effect matched a physical weight edit before export. All three edits kept the same parameter count.",
        "",
        "| Restoration | Query | Value | FACT | WEB | Reading | Route | Interaction |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *trials,
        "",
    ]


def file_audit(locked, rep):
    path = r.BASE / "audit.json"
    if not path.is_file():
        return []
    record = r.read(path)
    values = record["matrices"]
    if (
        record["selection"] != rep["selection"]
        or record["exports"] != rep["exports"]
        or set(values) != set(r.SITES)
        or any(
            not (0 < changed <= total and isfinite(norm) and norm > 0)
            for total, changed, norm in values.values()
        )
    ):
        raise ValueError("Incorrect file audit")
    lines = []
    for arm, sites in locked["arms"].items():
        total, changed, norm = zip(*(values[s] for s in sites), strict=True)
        lines.append(
            row(
                r.ARMS[arm],
                f"{sum(total):,}",
                f"{sum(changed):,}",
                f"{sum(x * x for x in norm) ** 0.5:.4f}",
            )
        )
    return [
        "A separate CPU check compared every stored BF16 tensor with the expected source. Each edit restored two matrices. Changed counts individual entries that differed numerically from the relabeled fit. The last column measures the Euclidean norm of that change. No parameters were removed.",
        "",
        "| Restoration | Matrix entries | Changed | Change norm |",
        "|---|---:|---:|---:|",
        *lines,
        "",
    ]


def verified(arm, rep):
    name = r.name(arm)
    fp = rep["exports"][arm]
    log = r.read(r.complete(arm))
    station = r.read(r.BASE / name / "test.json")
    answers = {
        k: check(r.read(path(name, k, "direct")), fp, k, "direct")
        for k in (r.FINAL, r.NEW)
    }
    if log != {
        "model": fp,
        "study": r.digest(rep),
        "routes": {k: r.digest(v) for k, v in answers.items()},
        "commands": r.digest(station),
    }:
        raise ValueError("Unverified restored student")
    return name, fp, station, answers[r.FINAL], answers[r.NEW]


def baseline(arm, locked):
    teacher = arm == "teacher"
    mode = "deliberating" if teacher else "direct"
    name = arm if teacher else r.label(r.SEED, arm)
    fp = path_for(name).name if teacher else locked["spec"]["sources"][arm]
    folder = r.commands.ROOT if teacher else r.BASE
    station = r.read(folder / name / "test.json")
    route = name if teacher else sample_name(r.SEED, arm, "plain")
    rows = check(r.read(path(route, r.FINAL, mode)), fp, r.FINAL, mode)
    if teacher:
        from route_suffix import done

        if not done("teacher", "native").is_file():
            return name, fp, station, rows, None
    return name, fp, station, rows, suffix_checked(arm, "native")[r.NEW, mode]


def mcp(name, fp):
    folder = public.OUT / ("teacher" if name == "teacher" else public.label(name))
    ref = r.read(public.OUT / "teacher/independent.json")
    if name != "teacher":
        if not (folder / "complete.json").is_file():
            return None
        complete = r.read(folder / "complete.json")
        if (
            complete["model"] != fp
            or complete["snapshots"]["independent"] != ref["digest"]
        ):
            raise ValueError("Mismatched independent research run")
    data = r.read(folder / "independent.json")
    if data["digest"] != ref["digest"] or [x["uid"] for x in data["rows"]] != [
        x["uid"] for x in ref["rows"]
    ]:
        raise ValueError("Changed evidence")
    return wins(data["rows"])


def results():
    head = [
        "### Can restoring a query and a value projection rescue tool calls?",
        "",
        "The [selection rule](ACTIVATIONS.md#which-projections-interfere-with-complete-tool-commands) uses fictional tasks. It favors changes that raise the probability of correct lookup commands and penalizes drops on reading and routes. The fitted source is the early model trained with relabeled even stops.",
        "",
    ]
    if not r.SCAN.is_file():
        return head + ["No verified projection map yet.", ""]
    locked, rep = r.validate()
    entries = []
    contrasts = []
    kept = {}
    names = {
        "teacher": "120B",
        "base": "Starting student",
        r.FIT: "Relabeled fit",
        **r.ARMS,
    }
    for arm, title in names.items():
        if arm in r.ARMS:
            if not r.complete(arm).is_file():
                continue
            info = verified(arm, rep)
        else:
            info = baseline(arm, locked)
        name, fp, station, routes, fresh = info
        if station["model"] != fp:
            raise ValueError("Wrong command source")
        stations = [
            {k for k, v in entries.items() if v}
            for entries in r.commands.outcomes(station, "test")
        ]
        exact = {
            q.uid
            for q, z in zip(r.panel(r.FINAL), routes, strict=True)
            if z["done"] and z["answer"] == q.gold
        }
        pairs = (
            [None, None]
            if fresh is None
            else [scores(fresh)[word]["both"] for word in WORDS]
        )
        decisions = mcp(name, fp)
        kept[arm] = [exact, *pairs, *stations, decisions]
        entries.append(row(title, *["–" if v is None else len(v) for v in kept[arm]]))
    for arm in r.ARMS:
        if arm not in kept:
            continue
        for ref in (
            "teacher",
            "base",
            r.FIT,
            *(("low", "random") if arm == "high" else ()),
        ):
            if ref not in kept:
                continue
            contrasts.append(
                row(
                    names[arm],
                    names[ref],
                    *[
                        "–"
                        if x is None or y is None
                        else f"{len(x - y)} / {len(y - x)}"
                        for x, y in zip(kept[arm], kept[ref], strict=True)
                    ],
                )
            )
    return (
        head
        + likelihood_tables(locked, rep)
        + file_audit(locked, rep)
        + [
            "Free generation uses reloaded weights. Routes counts 288 decisions. Each wording requires all four last-table decisions per start, out of 72. For each of 48 stations, FACT and WEB require both inequalities, Reading requires all four complete-evidence decisions, and All requires all eight actions. Independent counts 24 public MCP decisions. The teacher deliberates on routes and uses direct commands. Students answer directly. A dash means no verified result yet.",
            "",
            "| Model | Routes | Training wording | Alternate | FACT | WEB | Reading | All | Independent |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *entries,
            "",
            "Gained / lost successes against the indicated reference on the same cases.",
            "",
            "| Restoration | Reference | Routes | Training wording | Alternate | FACT | WEB | Reading | All | Independent |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *contrasts,
            "",
        ]
    )
