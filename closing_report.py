"""Publish layer effects and independent behavior without private records."""

from statistics import mean

import closing_edit as c
from depth_fit import sample_name
from followups import row
from reasoning_guard import ROOT, validate
from relay_study import check, panel, path
from route_restore_report import mcp


def summarize(observed, target):
    a, b = zip(*observed, strict=True)
    return [f"{mean(a):+.3f}", f"{mean(b):+.3f}", f"{c.distance(observed, target):.3f}"]


def successful(rows):
    return {
        r["uid"]
        for q, r in zip(panel(c.FINAL), rows, strict=True)
        if r["done"] and q.gold == r["answer"]
    }


def behavior(name, fp):
    p = ROOT / name
    if not (p / "complete.json").is_file():
        return ["–"] * 3
    if c.read(p / "complete.json")["model"] != fp:
        raise ValueError("Wrong reasoning model")
    record = c.read(p / "deliberating.json")
    _, pairs, _ = validate(record, fp, "deliberating")
    return [
        sum(pairs.values()),
        sum(g["correct"] for g in record["games"]),
        sum(r["done"] and not r["pred"] for r in record["rows"]),
    ]


def results():
    if not c.REPLAY.is_file():
        return []
    locked, rep = c.verified()
    sites = []
    for i in range(26):
        obs = locked["scan"][str(i)]
        gain = c.distance(locked["base"], locked["target"]) - c.distance(
            obs, locked["target"]
        )
        sites.append(
            row(
                i,
                *summarize(obs, locked["target"]),
                f"{gain:+.3f}",
                ", ".join(
                    v
                    for a, v in c.ARMS.items()
                    if i in locked["sites"][a] and a != "shuffle"
                )
                or "–",
            )
        )
    entries = []
    for key, title in (("target", "Unedited 3B"), ("base", "Route fit")):
        entries.append(
            row(title, "–", *summarize(rep[key], rep["target"]), "–", "–", "–", "–")
        )
    free = []
    src = locked["spec"]["recipient"]
    original = check(
        c.read(path(sample_name(c.SEED, "weakpermuted", "plain"), c.FINAL, "direct")),
        src,
        c.FINAL,
        "direct",
    )
    baseline = successful(original)
    tools = mcp(c.SOURCE, src)
    free.append(
        row(
            "Route fit",
            len(baseline),
            "–",
            "–",
            "–" if tools is None else len(tools),
            *behavior(c.SOURCE, src),
        )
    )
    for arm, title in c.ARMS.items():
        meta = rep["edits"][arm]
        joint = rep["swaps"].get(arm)
        entries.append(
            row(
                title,
                ", ".join(map(str, locked["sites"][arm])),
                *(summarize(joint, rep["target"]) if joint is not None else ["–"] * 3),
                *summarize(meta["replicate"], rep["target"]),
                f"{sum(v * v for v in meta['norms']) ** 0.5:.3f}",
            )
        )
        if c.done(arm).is_file():
            name = c.name(arm)
            fp = rep["exports"][arm]["digest"]
            rows = check(c.read(path(name, c.FINAL, "direct")), fp, c.FINAL, "direct")
            if c.read(c.done(arm)) != {
                "model": fp,
                "replication": c.digest(rep),
                "answers": c.digest(rows),
            }:
                raise ValueError("Changed route results")
            route = successful(rows)
            decisions = mcp(name, fp)
            free.append(
                row(
                    title,
                    len(route),
                    len(baseline - route),
                    len(route - baseline),
                    "–" if decisions is None else len(decisions),
                    *behavior(name, fp),
                )
            )
    return [
        "### Can the student distinguish closing its work from ending the reply?",
        "",
        "After an identical calculation, compare an open working section with one closed before the calculation. Open and Closed give the mean log odds of closing the section versus ending the entire reply. Positive favors closing. Gap is the mean absolute distance from the original model across both states, in nats. Other possible tokens remain available. Neither metric measures successful reasoning.",
        "",
        "The [edit protocol](ACTIVATIONS.md#where-does-the-student-lose-the-ability-to-finish-an-answer) selects four feed-forward blocks on 24 additions. On 32 different subtractions compare full output substitution with a fitted correction to each output matrix. The shuffled control keeps each target in its original state but changes its arithmetic example. Norm measures the joint change after rounding the weights. Parameter counts and stored tensor bytes are unchanged.",
        "",
        "| Model | Blocks | Swap open | Swap closed | Swap gap | Edit open | Edit closed | Edit gap | Norm |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *entries,
        "",
        "The following rows require reload agreement before free responses. Route gains and losses compare with the original fit. Tool calls use the original instructions. Pairs, games and empty final answers use the longer reasoning mode. A dash indicates an unavailable comparison.",
        "",
        "| Model | Routes /288 | Lost | Gained | Tools /24 | Pairs /112 | Games /24 | Empty /224 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *free,
        "",
        "The individual substitutions use only the initial additions. A positive improvement means the intervention reduced the gap. Layer numbering starts at zero.",
        "",
        "| Layer | Open | Closed | Gap | Improvement | Group |",
        "|---|---:|---:|---:|---:|---|",
        *sites,
        "",
    ]
