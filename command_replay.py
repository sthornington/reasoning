"""Replay frozen first replies with and without a narrow web syntax correction."""

import argparse
import re

import command_starts as c
import rule_repair as repair
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

g, MODE = c.g, c.MODE
BASE = repair.r.BASE
FILES = (
    BASE,
    repair.FULL,
    repair.HALF,
    repair.FLIP,
    repair.SMALL_FLIP,
    *repair.PROJECTIONS.values(),
)
ARMS = ("strict", "syntax")


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown continuation")
    return c.ROOT / k / "continuation.json"


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "command-replay-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "command_replay.py",
                k,
            ),
            (c.marker(k), g.marker(k, MODE), g.marker(BASE, MODE)),
        )


def normalize(text, done):
    """The only inputs are the completed reply and the ordinary syntax validator."""
    if not done or g.e.parse(text, done, g.book)[0] != "invalid":
        return text
    fields = text.split()
    joined = re.fullmatch(r"WEB([0-9]{4}-[0-9]{2})", text.strip())
    if joined:
        query = "WEB " + joined.group(1)
    elif len(fields) > 2 and fields[0] == "WEB":
        query = "WEB " + fields[1]
    else:
        return text
    return query if g.e.parse(query, True, g.book)[0] == "web" else text


def source(k):
    marker(k)
    if c.checked(k)["identical"] != 144:
        raise ValueError("First action replay changed")
    rec = read(c.marker(k))
    return (
        {
            "version": 1,
            "trace": rec["digest"],
            "config": rec["config"],
            "recipient": read(g.marker(BASE, MODE))["digest"],
        },
        rec["rows"],
    )


def replies(traces, arm):
    if arm not in ARMS:
        raise ValueError("Unknown parsing rule")
    return [
        (
            normalize(t["text"], t["done"]) if arm == "syntax" else t["text"],
            len(t["tokens"]),
            t["done"],
        )
        for t in traces
    ]


class FirstTurn:
    def __init__(self, engine, answers):
        self.engine = engine
        self.first = answers

    def generate(self, prompts, limit):
        if self.first is None:
            return self.engine.generate(prompts, limit)
        cat = read(g.h.x.h.SNAPSHOT)
        if (
            prompts != [g.render(q, [], cat) for q in g.panel()]
            or limit != g.t.MODE[MODE]
            or len(prompts) != len(self.first)
        ):
            raise ValueError("First turn mismatch")
        answers, self.first = self.first, None
        return answers


def results(traces, data, original, base):
    if set(data) != set(ARMS):
        raise ValueError("Missing parsing control")
    scores = {}
    changed = set()
    for arm in ARMS:
        rows = data[arm]
        scores[arm] = g.score(rows, MODE)
        for q, t, v, (text, length, done) in zip(
            g.panel(), traces, rows, replies(traces, arm), strict=True
        ):
            if q["uid"] != t["uid"] or v["actions"][0] != [
                *g.e.parse(text, done, g.book),
                length,
            ]:
                raise ValueError("Changed first reply")
            if text != t["text"]:
                changed.add((q["name"], q["condition"], q["above"]))
    strict, syntax = (scores[a] for a in ARMS)
    prior, now = strict["minimal"], syntax["minimal"]
    if prior & changed or strict["reading"] & changed:
        raise ValueError("Modified a valid first action")
    lost = base - original["minimal"]
    return [
        len(prior),
        len(prior ^ original["minimal"]),
        len(changed),
        len(now & changed),
        len(now & changed & lost),
        len(lost),
        len((now ^ prior) - changed),
        len(now),
        len(syntax["pairs"]),
        len(strict["reading"]),
        len(syntax["reading"]),
        len(now & base),
        len(strict["reading"] ^ syntax["reading"]),
    ]


def summarize(k, traces, data):
    return results(
        traces, data, g.checked(k, MODE)[0], g.checked(BASE, MODE)[0]["minimal"]
    )


def checked(k):
    cfg, traces = source(k)
    rec = read(marker(k))
    if cfg != rec["config"] or digest(rec["data"]) != rec["digest"]:
        raise ValueError("Stale continuation")
    return summarize(k, traces, rec["data"])


def run(k):
    cfg, traces = source(k)

    async def evaluate(engine, mode, items=None):
        if items is not None or mode != MODE:
            raise ValueError("Wrong probe")
        return {
            arm: await g.evaluate(FirstTurn(engine, replies(traces, arm)), MODE)
            for arm in ARMS
        }

    if k == BASE:
        data, _ = g.e.run_student(
            k, MODE, marker(k).with_suffix(""), evaluate_panel=evaluate
        )
    else:
        data, _ = g.t.trial.adapter(
            k,
            MODE,
            config=g.spec,
            path=lambda key, mode: marker(key),
            evaluator=evaluate,
            files=g.t.adapter_files(k),
        )
    if source(k)[0] != cfg:
        raise ValueError("Changed inputs")
    expected = summarize(k, traces, data)
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    if checked(k) != expected:
        raise ValueError("Changed continuation score")
    print(k, expected, flush=True)


def report():
    rows = [row(c.ALL[k], *checked(k)) for k in FILES if marker(k).exists()]
    if not rows:
        return []
    return [
        "### Did a valid command lead to a correct decision?",
        "",
        "The [continuation test](ACTIVATIONS.md#can-the-model-use-the-evidence-after-a-malformed-first-call) freezes each first reply and runs the remaining turns against the same MCP tools. Strict uses the original parser. Drift counts search outcomes that changed on strict replay. Changed includes all modified first calls. Solved counts modified calls followed by a complete minimal search and correct decision. Recovered counts cases among those solved that the starting student originally solved and this file lost. Other changes count search outcomes that differed without any parsing change. Final counts all minimal successes after the intervention. This diagnostic leaves the original scores unchanged.",
        "",
        "Same counts the starting student’s successful searches preserved in the final run. Read changes counts individual reading outcomes that differed between parsers.",
        "",
        "| File | Strict /120 | Drift | Changed /144 | Solved | Recovered | Lost | Other changes | Final /120 | Pairs /60 | Strict read /24 | Final read /24 | Same /13 | Read changes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", choices=FILES)
    run(parser.parse_args().file)
