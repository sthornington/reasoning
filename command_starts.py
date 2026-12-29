"""Local replay of the real first action, including the token where a web call breaks."""

import argparse
import re
from collections import Counter

import continue_command as cc
import gate_trial as g
import restore_web as w
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

FILES = (w.FIT, w.RAW, *w.FILES, *cc.FILES)
RULES = {"rule-selected": g.t.rm.FILES["rule-selected"], **g.t.rm.PROTECT}
CALCULATION = {"rule-work-bare": g.t.rm.PROCESS["rule-work-bare"], **g.t.rm.REUSE}
REPAIRS = {**g.t.rm.REPAIR, **g.t.rm.NULL}
ALL = {
    **{k: w.t.FILES[k] for k in FILES},
    **RULES,
    **g.t.rm.MATCH,
    **g.t.rm.BLEND,
    **CALCULATION,
    **REPAIRS,
}
ROOT = w.t.ROOT / "command-starts"
MODE = "direct"


def marker(k):
    if k not in ALL:
        raise ValueError("Unregistered web trace")
    return ROOT / k / "summary.json"


def config(k):
    marker(k)
    g.checked(k, MODE)
    return {
        "experiment": 1,
        "panel": g.spec(k, MODE),
        "deployment": read(g.marker(k, MODE))["digest"],
        "starts": list(w.WEB),
        "slots": g.e.pr.BATCH,
    }


class Tokens:
    def __init__(self):
        self.rows = []

    def add(self, query, ids):
        self.rows.append((query, ids))


async def collect(engine, mode, items=None):
    if mode != MODE or items is not None:
        raise ValueError("Unexpected first-action policy")
    cat = read(g.h.x.h.SNAPSHOT)
    questions = [g.render(q, [], cat) for q in g.panel()]
    tracker = Tokens()
    engine.engine.branches = tracker
    try:
        answers = engine.generate(questions, g.t.MODE[mode])
    finally:
        engine.engine.branches = None
    rows = []
    for q, request, (sent, ids), (text, length, done) in zip(
        g.panel(), questions, tracker.rows, answers, strict=True
    ):
        if sent != request or len(ids) != length:
            raise ValueError("Trace does not match engine output")
        rows.append({"uid": q["uid"], "tokens": ids, "done": done, "text": text})
    return rows


def issue(text, done, month, allowed):
    if not done:
        return "cutoff"
    parts = text.strip().split()
    if not parts or parts[0] != "WEB":
        return "other"
    if len(parts) != 2:
        return "bare" if len(parts) == 1 else "extra"
    if parts[1] == month:
        return "correct"
    if parts[1] in allowed:
        return "wrong"
    if not re.fullmatch(r"[0-9]{4}-(?:0[1-9]|1[012])", parts[1]):
        return "format"
    return "unknown"


def check(rows, prior, cases):
    score = Counter()
    for case, item, previous in zip(cases, rows, prior, strict=True):
        ids, done, text = item["tokens"], item["done"], item["text"]
        if (
            case["uid"] != item["uid"]
            or previous["uid"] != item["uid"]
            or not 0 < len(ids) <= g.t.MODE[MODE]
            or (ids[-1] == 2) != done
            or 2 in ids[:-1]
            or any(type(t) is not int or not 0 <= t < 131072 for t in ids)
            or (not done and (text or len(ids) != g.t.MODE[MODE]))
        ):
            raise ValueError("Unmatched decision trace")
        parsed = g.e.parse(text, done, g.book)
        score["identical"] += [*parsed, len(ids)] == previous["actions"][0]
        if case["condition"] != "card":
            continue
        score["n"] += 1
        score["W"] += ids[0] == w.WEB[0]
        score["WEB"] += ids[0] == w.WEB[1]
        score["verb"] += tuple(ids[:2]) == cc.VERB
        if done and re.fullmatch(r"WEB[0-9]{4}-(?:0[1-9]|1[012])", text.strip()):
            score["joined"] += 1
            score["joined_right"] += text.strip() == "WEB" + case["month"]
        tag = issue(text, done, case["month"], g.book.MONTHS.values())
        if tag == "extra":
            score["extra_right"] += text.split()[1] == case["month"]
        if (parsed[0] == "web") != (tag in ("correct", "wrong")):
            raise ValueError("Mismatched web command class")
        score[tag] += 1
    return score


def checked(k):
    rec = read(marker(k))
    if rec["config"] != config(k) or rec["digest"] != digest(rec["rows"]):
        raise ValueError("Stale replay")
    score = check(rec["rows"], read(g.marker(k, MODE))["data"]["rows"], g.panel())
    if score["n"] != 24 or len(rec["rows"]) != 144:
        raise ValueError("Incomplete replay")
    return score


def run(k):
    cfg = config(k)
    if k in g.t.rm.ALL:
        rows, _ = g.t.trial.adapter(
            k,
            MODE,
            config=g.spec,
            path=lambda key, mode: marker(key),
            evaluator=collect,
            files=g.t.adapter_files(k),
        )
    else:
        rows, _ = g.e.run_student(k, MODE, marker(k).parent, evaluate_panel=collect)
    score = check(rows, read(g.marker(k, MODE))["data"]["rows"], g.panel())
    if score["n"] != 24 or cfg != config(k):
        raise ValueError("Changed source")
    write(marker(k), {"config": cfg, "rows": rows, "digest": digest(rows)})
    print(k, dict(checked(k)), flush=True)


def jobs(files=FILES):
    from campaign import Work

    for k in files:
        yield Work(
            "command-starts-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "command_starts.py",
                k,
            ),
            (g.marker(k, MODE),),
        )


def lost_calls(cases, prior, replay, lost):
    """Classify only matched replays of searches the original recipient completed."""
    counts = Counter()
    seen = set()
    for case, before, after in zip(cases, prior, replay, strict=True):
        if before["uid"] != case["uid"] or after["uid"] != case["uid"]:
            raise ValueError("Wrong replay order")
        key = case["name"], case["condition"], case["above"]
        if key not in lost:
            continue
        seen.add(key)
        first = before["actions"][0]
        if first[0] != "invalid":
            continue
        counts["invalid"] += 1
        text = after["text"]
        action = g.e.parse(text, after["done"], g.book)
        if first != [*action, len(after["tokens"])] or case["condition"] != "card":
            continue
        counts["matched"] += 1
        fields = text.split()
        month = case["month"]
        counts["joined"] += text.strip() == "WEB" + month
        counts["extra"] += len(fields) > 2 and fields[:2] == ["WEB", month]
        counts["bare"] += fields == ["WEB"]
    if seen != lost:
        raise ValueError("Missing search loss")
    return [
        len(lost),
        *(counts[x] for x in ("invalid", "matched", "joined", "extra", "bare")),
    ]


def report(files=ALL):
    table = []
    joined = []
    extra = []
    losses = []
    base = None
    for k in files:
        if marker(k).exists():
            score = checked(k)
            if k in REPAIRS:
                if base is None:
                    base = g.checked(w.FILES[-1], MODE)[0]["minimal"]
                results, data = g.checked_run(k, MODE)
                counts = lost_calls(
                    g.panel(),
                    data["rows"],
                    read(marker(k))["rows"],
                    base - results["minimal"],
                )
                losses.append(row(ALL[k], *counts))
            if k in CALCULATION or k in REPAIRS:
                extra.append(
                    row(
                        ALL[k],
                        score["correct"],
                        score["extra"],
                        score["extra_right"],
                        score["correct"] + score["extra_right"],
                    )
                )
            if k in g.t.rm.ALL or k == w.FILES[-1]:
                joined.append(
                    row(ALL[k], score["verb"], score["joined"], score["joined_right"])
                )
            table.append(
                row(
                    ALL[k],
                    *[
                        score[f]
                        for f in (
                            "identical",
                            "W",
                            "WEB",
                            "correct",
                            "wrong",
                            "unknown",
                            "format",
                            "bare",
                            "extra",
                            "other",
                            "cutoff",
                        )
                    ],
                )
            )
    if not table:
        return []
    return [
        "### Why did a predicted web start fail to produce a valid command?",
        "",
        "Replay the first turns in the same batches and order with the deployed inference engine. Agreement requires the original parsed action, argument and token count. The remaining columns use just the 24 questions with the right card and no measurement. W and WEB count the two possible starting tokens. These counts can overlap the action categories.",
        "",
        "Right and Wrong count valid web calls to the target month or another available month. Unlisted is a calendar month absent from the catalog. Format is a malformed month. Bare means WEB alone. Extra means too many arguments. Other covers responses without the exact WEB verb. Limit counts unfinished responses.",
        "",
        "| File | Agreement /144 | W | WEB | Right | Wrong | Unlisted | Format | Bare | Extra | Other | Limit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "For the rule adapters and their recipient, count responses beginning with the two-token web verb. Joined counts replies consisting solely of WEB immediately followed by a calendar month without a space. Right month counts the subset with the requested argument. These replies remain invalid in all task scores.",
        "",
        "| File | Two-token verb /24 | Joined /24 | Joined with right month /24 |",
        "|---|---:|---:|---:|",
        *joined,
        "",
        *(
            [
                "Of the starting 2.69B student’s 13 completed searches, Lost counts those the edit missed. Invalid counts rejections on the first turn. Matched requires the correct card in the prompt and identical parsed action and length on replay. The last three columns count matched invalid replies that joined the correct month to the verb, appended extra fields after the correct month, or wrote the verb alone. Other errors remain unclassified. No invalid reply earns credit.",
                "",
                "| File | Lost /13 | Invalid | Matched | Joined right | Extra after right | Bare |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *losses,
                "",
            ]
            if losses
            else []
        ),
        *(
            [
                "The calculation adapters sometimes write the right command and month, then add more arguments. Right prefix counts valid correct calls plus finished replies whose first two whitespace-separated fields are the correct verb and month. All replies with extra fields remain invalid. A correct prefix cannot establish what the model would have done after receiving a tool result.",
                "",
                "| File | Valid and correct /24 | Extra fields /24 | Extra with right month first /24 | Right prefix /24 |",
                "|---|---:|---:|---:|---:|",
                *extra,
                "",
            ]
            if extra
            else []
        ),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", choices=ALL)
    run(parser.parse_args().file)
