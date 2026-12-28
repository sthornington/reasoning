"""Separate ending prematurely from completion, month selection and grounded answers."""

import command_starts as starts
import continue_command as c
import month_progress as mp
import preserve_report as pr
import restore_web_report as r
import state_tools as s
from followups import row

w = c.w


def counts(info):
    incomplete = info["start"][::2]
    complete = info["start"][1::2]
    separator = info["space"][::2]
    return [
        sum(incomplete),
        sum(separator),
        len(complete) - sum(complete),
        sum(
            space and not following
            for space, following in zip(separator, complete, strict=True)
        ),
    ]


def actual(keys, files):
    rows = []
    for k in keys:
        if not starts.marker(k).exists():
            continue
        g = r.g
        summary = starts.checked(k)
        cases = g.panel()
        trace = r.read(starts.marker(k))["rows"]
        observed = []
        for q, record in zip(cases, trace, strict=True):
            if q["condition"] != "card":
                continue
            tokens = record["tokens"]
            after = tuple(tokens[:2]) == c.VERB
            space = after and tokens[2:3] == [c.SPACE]
            observed.append(((q["name"], q["above"]), after, space))
        flags = files[k]["test"]["space"][::2]
        overlap = sum(
            flag and space
            for flag, (_, _, space) in zip(flags, sorted(observed), strict=True)
        )
        results = g.checked(k, "direct")[0]
        rows.append(
            row(
                w.t.FILES[k],
                summary["identical"],
                sum(v[1] for v in observed),
                sum(flags),
                sum(v[2] for v in observed),
                overlap,
                summary["correct"],
                sum(m[1] == "card" for m in results["minimal"]),
            )
        )
    return rows


def catalogs():
    """Compare the same files and budgets across different evidence requirements."""
    g = r.g
    rows = []
    for mode, limit in s.MODE.items():
        a = s.checked("teacher", mode)[0]["tools"]
        b = g.checked("teacher", mode)[0]["minimal"]
        for k in ("teacher", s.INTACT, w.FIT, w.RAW, *w.FILES, *c.FILES):
            if k != "teacher" and not (
                s.marker(k, mode).exists() and g.marker(k, mode).exists()
            ):
                continue
            first = s.checked(k, mode)[0]
            second = g.checked(k, mode)[0]
            rows.append(
                row(
                    limit,
                    g.FILES[k],
                    first["first"],
                    len(first["tools"]),
                    len(a & first["tools"]),
                    first["read"],
                    len(second["first"]),
                    len(second["minimal"]),
                    len(b & second["minimal"]),
                    len(second["reading"]),
                )
            )
    return rows


def report():
    if not c.DONE.exists():
        return []
    cfg, data = c.verified()
    selection, repeat = data["discover"], data["repeat"]
    choices = w.select(selection)
    table = []
    for label, layers in zip(("Selected", "Quiet"), choices, strict=True):
        for i in layers:
            values = repeat["layers"][str(i)]
            table.append(
                row(
                    label,
                    i,
                    *r.effects(selection["base"], selection["layers"][str(i)]["all"]),
                    *r.effects(repeat["base"], values["all"]),
                    *r.effects(repeat["base"], values["last"]),
                )
            )
    keys = (w.FIT, w.RAW, *c.FILES)
    files = data["files"]
    combined = []
    for k in keys:
        item = files[k]
        base = files[item.get("base", k)]["test"]
        combined.append(
            row(
                w.t.FILES[k],
                ", ".join(map(str, item.get("layers", []))) or "–",
                *r.effects(base, item["test"]),
                *counts(item["test"]),
                f"{w.x.error(data, item['losses']):.5f}",
            )
        )
    tasks, costs = mp.comparisons(w.FIT, keys)
    return [
        "### Does refitting make the model stop before giving the month?",
        "",
        f"The [continuation test](ACTIVATIONS.md#does-refitting-make-the-model-stop-before-giving-the-month) uses two copies of the same card question. One prompt ends after the web verb. The other ends after the correct month. Only the activation probe receives these prefixes. The deployed model must generate its entire command. The files contain {cfg['parameters']:,} parameters and {cfg['bytes']:,} bytes each.",
        "",
        "Measure the best continuation logit minus the end logit. Verb and Month give the changes in this margin after each prefix. Score subtracts any positive Month change from the Verb change. Choose one layer per depth range and a quiet control on the training catalog. Repeat tests different names and months. Last changes only the last prompt position on Repeat.",
        "",
        "| Group | Layer | Verb | Month | Score | Repeat verb | Repeat month | Repeat score | Last verb | Last month | Last score |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "The reverse edit starts from the unfitted model and copies the same layers from the fitted model. Other changes start from the fitted model. Space counts the required separator after the verb. Stop counts responses that stop after the supplied month. Both requires those two choices on the same question. Premise error measures the internal response on 32 reasoning pairs. Each file must reproduce its activation intervention after reload.",
        "",
        "| File | Layers | Verb | Month | Score | Continue /24 | Space /24 | Stop /24 | Both /24 | Premise error |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *combined,
        "",
        "The first action replay checks agreement on the parsed action, argument and length. The other counts use the same 24 missing measurements. Expected space counts the probe predictions and Actual space counts deployed responses with the original two verb tokens followed by the separator. Shared counts questions satisfying both.",
        "",
        "| File | Agreement /144 | Verb tokens | Expected space | Actual space | Shared | Correct month | Completed search |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *actual(keys, files),
        "",
        "All 72 searches in the first catalog need a database lookup first. The independent catalog has 120 searches, including 72 needing the database and 48 needing the web first. Both include 24 reading controls. First call counts correct initial requests. Kept counts teacher searches completed by the student at the same budget.",
        "",
        "| Tokens | File | First call /72 | Done /72 | Kept | Read /24 | First call /120 | Done /120 | Kept | Read /24 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *catalogs(),
        "",
        "The 32-pair reasoning test counts the teacher's 31 successes. Gains and losses compare the fitted individual ranking to the named file. Descriptive intervals resample pairs within skill.",
        "",
        "| File | Fit kept | File kept | Both | Gained | Lost | Net | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *r.paired(keys),
        "",
        "On the larger catalog, Right counts correct first calls. Done requires completing a search correctly with the shortest valid sequence of calls. Reading supplies the evidence.",
        "",
        "| Tokens | File | Web | Database | Answer | Invalid | Cutoff | Right | Done | Pairs /60 | Reading /24 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *pr.actions(["teacher", *keys]),
        "",
        "Reference counts teacher successes. Gains and losses are measured against the fitted file on these same successes. All lost also counts losses on teacher misses.",
        "",
        "| Panel | File | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *tasks,
        "",
        "| Panel | File | Runtime buffers MiB | Total batch seconds |",
        "|---|---|---:|---:|",
        *costs,
        "",
    ]
