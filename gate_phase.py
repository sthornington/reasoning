"""Separate the adapter's effect on generated work from its effect on a tool command."""

import argparse

import contract_trial as host
import gate_boundary as b
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

g, policy = b.g, b.policy
CAP = 48
BUDGET = CAP + len(policy.END) + policy.LIMIT
MODES = {
    "Neither": (False, False),
    "Command": (False, True),
    "Work": (True, False),
    "Both": (True, True),
}


def marker(k, mode=b.MODE):
    return b.marker(k, mode).with_name("phase.json")


def config(k, mode=b.MODE):
    return {
        **b.config(k, mode),
        "phase": 1,
        "stages": digest(MODES),
        "cap": CAP,
        "budget_turn": BUDGET,
    }


def prefix(tokens):
    if not tokens or len(tokens) > CAP or 2 in tokens[:-1]:
        raise ValueError("Invalid generation")
    if 35 in tokens:
        return tokens[: tokens.index(35)], "closed"
    if tokens[-1] == 2:
        return tokens[:-1], "early"
    if len(tokens) != CAP:
        raise ValueError("Early stop without a control token")
    return tokens, "limit"


class Reader(b.Reader):
    def __init__(self, engine, stages, first_cache):
        super().__init__(engine, "prefix")
        self.work, self.command = stages
        self.cache = first_cache
        original = engine.engine
        self.long = g.e.pr.Portable(
            host.AdapterRequests(original.client, self.work), original.slots, b.MODE
        )
        self.direct = g.e.pr.Portable(
            host.AdapterRequests(original.client, self.command),
            original.slots,
            "direct",
        )
        self.reused = 0

    def batch(self, prompts):
        # Cache only the first round, where all prompts are independent of model choices.
        key = digest(prompts)
        if not self.actions and key in self.cache:
            if not self.command:
                raise ValueError("Unexpected duplicate prompt batch")
            work = self.cache[key]
            self.reused += len(work)
        else:
            if not self.actions and self.command:
                raise ValueError("Different first-round inputs")
            work = []
            for r in self.long.complete(prompts, CAP, cache_prompt=False):
                self.long.decode(r, CAP)
                tokens = r["tokens"]
                work.append((*prefix(tokens), len(tokens)))
            if not self.actions:
                self.cache[key] = work
        final = [p + w + policy.END for p, (w, _, _) in zip(prompts, work, strict=True)]
        decoded = self.direct.complete(final, policy.LIMIT, cache_prompt=False)
        out = []
        for (_, state, charged), r in zip(work, decoded, strict=True):
            self.states[state] += 1
            answer, n, done = self.direct.decode(r, policy.LIMIT)
            out.append((answer, charged + len(policy.END) + n + int(done), done))
        return out


async def evaluate(engine, mode):
    if mode != b.MODE or engine.advice != g.e.guidance():
        raise ValueError("Unmatched guidance")
    data = {}
    for title, stages in MODES.items():
        if not stages[1]:
            cache = {}
        reader = Reader(engine, stages, cache)
        rows = await g.evaluate(reader, mode)
        scores = g.score(rows, mode)
        data[title] = {
            "rows": rows,
            "states": dict(reader.states),
            "reused": reader.reused,
            "work": reader.long.client.count,
            "command": reader.direct.client.count,
        }
        engine.engine.calls.extend(reader.actions)
        print(title, {name: len(v) for name, v in scores.items()}, flush=True)
        if stages[1]:
            cache.clear()
    return data


def validate(data):
    if set(data) != set(MODES):
        raise ValueError("Incomplete phase study")
    values = {}
    for title, record in data.items():
        n = sum(len(r["actions"]) for r in record["rows"])
        if (
            record["command"] != n
            or record["work"] + record["reused"] != n
            or record["reused"] != int(MODES[title][1]) * len(g.panel())
            or set(record["states"]) - {"closed", "early", "limit"}
            or sum(record["states"].values()) != n
            or any(
                not 1 <= t[2] <= BUDGET for r in record["rows"] for t in r["actions"]
            )
        ):
            raise ValueError("Mismatched workload or budget")
        values[title] = g.score(record["rows"], b.MODE)
    return values


def checked(k):
    doc = read(marker(k))
    if doc["config"] != config(k) or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed stage trial")
    return doc["data"], validate(doc["data"]["runs"])


def run(k):
    cfg = config(k)
    runs, cost = g.t.trial.adapter(
        k,
        b.MODE,
        config=config,
        path=marker,
        evaluator=evaluate,
        files=g.t.adapter_files(k),
    )
    validate(runs)
    if cfg != config(k):
        raise ValueError("Changed inputs")
    data = {"runs": runs, "cost": cost}
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    checked(k)


def jobs():
    from campaign import Work

    for k in b.prior.FILES:
        yield Work(
            "gate-phase-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "gate_phase.py",
                k,
            ),
            (b.marker(k), g.marker(g.t.order.MODELS[g.t.order.family(k)], b.MODE)),
        )


def report():
    lines = []
    for k in b.prior.FILES:
        if not marker(k).is_file():
            continue
        data, scores = checked(k)
        for title in MODES:
            result = scores[title]
            raw = data["runs"][title]["rows"]
            lines.append(
                row(
                    g.FILES[k],
                    title,
                    *b.prior.first(raw),
                    len(result["first"]),
                    len(result["minimal"]),
                    len(result["reading"]),
                    len(scores["Both"]["minimal"] - result["minimal"]),
                    len(result["minimal"] - scores["Both"]["minimal"]),
                )
            )
    if not lines:
        return []
    return [
        "### Which stage needs the tool adapter?",
        "",
        "Use [a single resident adapter](ACTIVATIONS.md#does-the-tool-adapter-help-while-generating-work-or-while-decoding-commands) for work, commands, both or neither. Each turn allows 48 work tokens, three control tokens and 24 command tokens. Each command pass recomputes the full context at its own scale. Both command variants use identical first-turn work generated at that work scale. The first four counts show initial actions on 120 lookup tasks. Right requires a correct source and argument. Strict requires completion. Reading uses separate controls. Lost and gained compare strict successes with the adapter in both stages. This short schedule differs from unrestricted deliberation.",
        "",
        "| File | Active during | Card | Web | Answer | Other | Right | Strict | Reading | Lost | Gained |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=b.prior.FILES)
    run(parser.parse_args().key)
