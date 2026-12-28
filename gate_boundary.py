"""Test whether generated work or the response prefix changes evidence use."""

import argparse
import time
from collections import Counter

import answer_reserve as policy
import gate_guidance as prior
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

g = prior.g
MODE = "deliberating"
CONDITIONS = {"bare": (False, False), "work": (True, False), "prefix": (True, True)}
TITLE = {
    "bare": "No work",
    "direct": "No work, label",
    "work": "Work",
    "prefix": "Work, label",
}


def marker(k, mode=MODE):
    if mode != MODE or k not in prior.FILES:
        raise ValueError("Invalid boundary experiment")
    return g.marker(k, mode).with_name("boundary.json")


def config(k, mode=MODE):
    marker(k, mode)
    return {
        **g.spec(k, mode),
        "version_boundary": 1,
        "supplement": digest(g.e.guidance()),
        "conditions": digest(CONDITIONS),
        "end": policy.END,
        "limits": [policy.CAP, policy.LIMIT],
    }


def split(tokens):
    if not tokens or len(tokens) > policy.CAP or 2 in tokens[:-1]:
        raise ValueError("Invalid continuation")
    if 35 in tokens:
        return tokens[: tokens.index(35)], "closed"
    if tokens[-1] == 2:
        return tokens[:-1], "early"
    if len(tokens) != policy.CAP:
        raise ValueError("Unexpected work truncation")
    return tokens, "limit"


class Reader:
    """No evidence labels or answers enter the decoding policy."""

    def __init__(self, engine, name):
        self.generate_work, self.label = CONDITIONS[name]
        self.long = engine.engine
        self.direct = g.e.pr.Portable(self.long.client, self.long.slots, "direct")
        self.advice = engine.advice
        self.actions = []
        self.states = Counter()
        self.first = []

    def batch(self, prompts):
        ends = policy.END if self.label else policy.END[:1]
        work = [[] for _ in prompts]
        lengths = [0] * len(prompts)
        if self.generate_work:
            results = self.long.complete(prompts, policy.CAP)
            for i, result in enumerate(results):
                self.long.decode(result, policy.CAP)
                work[i], state = split(result["tokens"])
                lengths[i] = len(result["tokens"])
                self.states[state] += 1
        if not self.actions:
            self.first.extend(
                digest((p, r)) for p, r in zip(prompts, work, strict=True)
            )
        final = [p + w + ends for p, w in zip(prompts, work, strict=True)]
        out = []
        for n, r in zip(
            lengths, self.direct.complete(final, policy.LIMIT), strict=True
        ):
            text, used, done = self.direct.decode(r, policy.LIMIT)
            # Include discarded suffixes and every control token supplied after the opening.
            total = n + len(ends) + used + int(done)
            if not 0 < total <= policy.BUDGET:
                raise ValueError("Tool budget exceeded")
            out.append((text, total, done))
        return out

    def generate(self, requests, limit):
        if limit != policy.BUDGET:
            raise ValueError("Invalid turn budget")
        prompts = []
        for system, question in requests:
            seq = self.long.client.tokens(system + self.advice, question)
            if (
                seq[:2] != [1, 17]
                or seq[-4:] != [34, *policy.END]
                or len(seq) + limit >= g.e.pr.CONTEXT
            ):
                raise ValueError("Changed tool template")
            prompts.append(seq[:-3])
        start = time.monotonic()
        out = []
        for i in range(0, len(prompts), self.long.slots):
            out.extend(self.batch(prompts[i : i + self.long.slots]))
        elapsed = time.monotonic() - start
        self.actions.append([len(out), sum(n for _, n, _ in out), elapsed])
        return out


async def evaluate(engine, mode):
    if mode != MODE or engine.advice != g.e.guidance():
        raise ValueError("Unexpected tool guidance")
    data = {}
    traces = {}
    for name in CONDITIONS:
        reader = Reader(engine, name)
        rows = await g.evaluate(reader, mode)
        traces[name] = reader.first
        data[name] = {
            "rows": rows,
            "states": dict(reader.states),
            "calls": reader.actions,
        }
        engine.engine.calls.extend(reader.actions)
        print(name, {i: len(v) for i, v in g.score(rows, mode).items()}, flush=True)
    if any(len(x) != len(g.panel()) for x in traces.values()):
        raise ValueError("Missing first turns")
    return {
        "runs": data,
        "same": sum(
            a == b for a, b in zip(traces["work"], traces["prefix"], strict=True)
        ),
    }


def validate(data):
    runs = data["runs"]
    if set(runs) != set(CONDITIONS) or not 0 <= data["same"] <= len(g.panel()):
        raise ValueError("Missing intervention")
    scores = {}
    for name, r in runs.items():
        scores[name] = g.score(r["rows"], MODE)
        n = sum(len(x["actions"]) for x in r["rows"])
        tokens = sum(turn[2] for x in r["rows"] for turn in x["actions"])
        if (
            sum(x[0] for x in r["calls"]) != n
            or sum(x[1] for x in r["calls"]) != tokens
            or not 1 <= len(r["calls"]) <= 3
            or any(not 0 < x[2] < 1e5 for x in r["calls"])
            or set(r["states"]) - {"closed", "limit", "early"}
            or sum(r["states"].values()) != n * int(CONDITIONS[name][0])
        ):
            raise ValueError("Invalid generation costs")
    return scores


def checked(k):
    doc = read(marker(k))
    data = doc["data"]
    if (
        doc["config"] != config(k)
        or doc["digest"] != digest(data)
        or not 0 < sum(data["cost"]["buffers"].values()) < 1e6
    ):
        raise ValueError("Invalid boundary file")
    return data, validate(data)


def run(k):
    cfg = config(k)
    data, cost = g.t.trial.adapter(
        k,
        MODE,
        config=config,
        path=marker,
        evaluator=evaluate,
        files=g.t.adapter_files(k),
    )
    data["cost"] = cost
    if config(k) != cfg:
        raise ValueError("Conditions changed")
    validate(data)
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    checked(k)


def jobs():
    from campaign import Work

    for k in prior.FILES:
        yield Work(
            "boundary-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "gate_boundary.py",
                k,
            ),
            (prior.marker(k, "direct"), g.marker(k, MODE), g.marker("teacher", MODE)),
        )


def report():
    lines, paired = [], []
    for k in prior.FILES:
        if not marker(k).is_file():
            continue
        data, scores = checked(k)
        scores["direct"] = prior.checked(k, "direct")
        runs = data["runs"]
        direct = read(prior.marker(k, "direct"))["data"]
        for name, title in TITLE.items():
            r = direct if name == "direct" else runs[name]
            seconds = (
                r["cost"]["seconds"]
                if name == "direct"
                else sum(c[2] for c in r["calls"])
            )
            score = scores[name]
            lines.append(
                row(
                    g.FILES[k],
                    title,
                    *prior.first(r["rows"]),
                    len(score["first"]),
                    len(score["minimal"]),
                    len(score["reading"]),
                    f"{seconds:.1f}",
                )
            )
        for a, b in (("bare", "direct"), ("work", "prefix"), ("direct", "prefix")):
            left, right = scores[a]["minimal"], scores[b]["minimal"]
            paired.append(
                row(
                    g.FILES[k],
                    TITLE[a],
                    TITLE[b],
                    len(left - right),
                    len(left & right),
                    len(right - left),
                    data["same"] if a == "work" else "–",
                )
            )
    if not lines:
        return []
    return [
        "### Do the students still search after generating their own work?",
        "",
        "The [answer boundary experiment](ACTIVATIONS.md#does-the-response-label-change-the-choice-to-search) holds guidance and evidence fixed. Only the work and the two-token response label vary. The first four counts describe initial actions on 120 lookup tasks. Right requires the correct first tool and argument. Strict requires all the necessary lookups and a supported decision. Reading uses 24 cases where no lookup is needed. Times cover generation and response decoding across all 144 cases.",
        "",
        "| File | Condition | Card | Web | Answer | Other | Right | Strict | Reading | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "Lost and gained compare exact task identities. Same work counts identical first-turn input and retained work token sequences out of 144 before changing the label. Models generate their own subsequent turns. The comparison is exploratory and uses the same catalog where students first answered prematurely.",
        "",
        "| File | From | To | Lost | Kept | Gained | Same work /144 |",
        "|---|---|---|---:|---:|---:|---:|",
        *paired,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=prior.FILES)
    run(parser.parse_args().key)
