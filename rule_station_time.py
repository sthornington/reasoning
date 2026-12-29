"""Reserve an action on the station tasks and exchange opening work in memory."""

import asyncio
import sys
import time

import answer_reserve as reserve
import rule_station_cue as cue
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s = cue.s
ROOT = s.d.ROOT / "timing"
MODE = "deliberating"
ARMS = ("during", "shield")
CAPS = (64, 741)
STATES = ("closed", "limit", "early")
OTHER = {"neither": "card", "card": "neither", "wrong": "mismatch", "mismatch": "wrong"}


def marker(arm, cap):
    if arm not in ARMS or type(cap) is not int or cap not in CAPS:
        raise ValueError("Unregistered station reserve")
    return ROOT / f"{arm}-{cap}.json"


def job(arm, cap):
    from campaign import Work

    return Work(
        f"station-{arm}-reserve-{cap}",
        marker(arm, cap),
        (*s.job(arm, "direct").command[:-3], "rule_station_time.py", arm, str(cap)),
        (s.marker(arm, MODE), cue.marker(arm, cue.ADDED), s.marker(s.TEACHER, MODE)),
    )


def config(arm, cap):
    base = s.config(arm, MODE)
    if base["budget"] != reserve.BUDGET or (
        reserve.CAP,
        reserve.END,
        reserve.LIMIT,
    ) != (741, [35, 6566, 1058], 24):
        raise ValueError("Changed schedule")
    return {
        **base,
        "schedule": [cap, reserve.END, reserve.LIMIT],
        "references": [read(p)["digest"] for p in job(arm, cap).requires],
    }


class Timed(s.e.pr.Portable):
    def __init__(self, client, slots, cap):
        super().__init__(client, slots, MODE)
        self.direct = s.e.pr.Portable(client, slots, "direct")
        self.cap = cap
        self.openings = []
        self.states = []

    def generate(self, inputs, budget):
        if budget != reserve.BUDGET or not inputs:
            raise ValueError("Wrong allowance")
        capture = self.cap == CAPS[0] and not self.states
        out = []
        for i in range(0, len(inputs), self.slots):
            prompts = [self.ids[q] for q in inputs[i : i + self.slots]]
            traces = [] if capture else None
            batch = reserve.generate(
                self, self.direct, prompts, cap=self.cap, traces=traces
            )
            for j, reply in enumerate(batch):
                if capture:
                    ids = traces[j]
                    if (
                        35 not in ids
                        or 2 in ids[: ids.index(35)]
                        or ids.index(35) > self.cap
                    ):
                        raise ValueError("Bad work boundary")
                    self.openings.append((prompts[j], ids[: ids.index(35)]))
                self.states.append(reply.state)
                # Student charges one stop token itself.
                out.append((reply.text, reply.tokens - int(reply.done), reply.done))
        return out


def key(q):
    return q["name"], q["condition"], q["above"]


def partners(cases, openings):
    source = {key(q): inputs for q, inputs in zip(cases, openings, strict=True)}
    if len(source) != len(cases):
        raise ValueError("Repeated opening")
    for case in cases:
        name, c, up = key(case)
        if c not in OTHER:
            continue
        prompt, own = source[name, c, up]
        swap = source[name, OTHER[c], up][1]
        flipped = source[name, c, not up][1]
        both = source[name, OTHER[c], not up][1]
        n = min(map(len, (own, swap, flipped, both)))
        if prompt[-1:] != [34] or n > CAPS[0]:
            raise ValueError("Unexpected work")
        yield case, n, [prompt + w[:n] + reserve.END for w in (own, swap, flipped)]


def classify(case, pair):
    required = s.e.NEEDS[case["need"]][0]
    kind, value = pair
    if kind not in ("facts", "web") or value != s.e.keys(case)[kind]:
        return "other"
    return "current" if kind == required else "alternate"


def probe(engine, book):
    groups = list(partners(s.d.panel(book), engine.openings))
    batch = engine.direct
    inputs = [ids for _, _, rows in groups for ids in rows]
    raw = []
    for i in range(0, len(inputs), batch.slots):
        raw.extend(
            batch.complete(
                inputs[i : i + batch.slots], reserve.LIMIT, cache_prompt=False
            )
        )
    if len(raw) != len(inputs):
        raise ValueError("Incomplete opening probe")
    results = []
    for i, (case, n, _) in enumerate(groups):
        outcomes = []
        for response in raw[3 * i : 3 * i + 3]:
            text, _, done = batch.decode(response, reserve.LIMIT)
            outcomes.append(classify(case, s.e.parse(text, done, book)))
        results.append([case["uid"], n, *outcomes])
    return results


def validate(data, cap, book):
    actions = [a for r in data["rows"] for a in r["actions"]]
    if (
        len(data["states"]) != len(actions)
        or set(data["states"]) - set(STATES)
        or any(
            type(t[2]) is not int
            or not 1 <= t[2] <= cap + len(reserve.END) + reserve.LIMIT
            for t in actions
        )
    ):
        raise ValueError("Bad action costs")
    ordered = [
        r["actions"][turn]
        for turn in range(3)
        for r in data["rows"]
        if turn < len(r["actions"])
    ]
    for state, action in zip(data["states"], ordered, strict=True):
        if state == "limit" and action[2] <= cap + len(reserve.END):
            raise ValueError("Missing action after forced close")
    rows = data["probe"]
    if cap != CAPS[0]:
        if rows or data["probe_seconds"] != 0:
            raise ValueError("Probe at wrong budget")
        return
    if len(rows) != 96 or not 0 < data["probe_seconds"] < 1e6:
        raise ValueError("Incomplete probe")
    lengths = {}
    cases = [q for q in s.d.panel(book) if q["condition"] in OTHER]
    for q, (uid, n, a, b, c) in zip(cases, rows, strict=True):
        name, cond, _ = key(q)
        block = name, min(cond, OTHER[cond])
        if (
            uid != q["uid"]
            or type(n) is not int
            or not 0 <= n <= cap
            or n != lengths.setdefault(block, n)
            or {a, b, c} - {"current", "alternate", "other"}
        ):
            raise ValueError("Changed opening probe")
    if len(lengths) != 24:
        raise ValueError("Unmatched openings")


def checked(arm, cap, path=None):
    doc = read(path or marker(arm, cap))
    data = doc["data"]
    if doc["config"] != config(arm, cap) or doc["digest"] != digest(data):
        raise ValueError("Changed station replay")
    s.validate_buffers(data["buffers"])
    book = s.d.load()
    scores = s.score(data, MODE, book)
    validate(data, cap, book)
    return scores, data


def run(arm, cap):
    ROOT.mkdir(parents=True, exist_ok=True)
    file = marker(arm, cap)
    s.checked(arm, MODE)
    cue.checked(arm, cue.ADDED)
    s.checked(s.TEACHER, MODE)
    cfg = config(arm, cap)
    model, adapter = s.paths(arm)

    def verify():
        if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Changed student")

    verify()
    log = file.with_suffix(".log")
    with (
        log.open("w") as stream,
        s.e.server(
            model,
            str(s.t.c.m.runtime.SERVER),
            slots=cfg["batch"],
            log=stream,
            context_per_slot=s.e.pr.CONTEXT,
            show_buffers=True,
            adapter=adapter,
        ) as client,
    ):
        s.e.pr.check_template(client)
        s.t.live.criterion.verify_adapter(client, adapter)
        runner = s.e.Student(client, MODE, cfg["batch"])
        runner.engine = Timed(client, cfg["batch"], cap)
        data = asyncio.run(s.collect(runner, MODE))
        data.update(states=runner.engine.states, probe=[], probe_seconds=0)
        book = s.d.load()
        s.score(data, MODE, book)
        if cap == CAPS[0]:
            start = time.monotonic()
            data["probe"] = probe(runner.engine, book)
            data["probe_seconds"] = time.monotonic() - start
        s.t.live.criterion.verify_adapter(client, adapter)
    data["buffers"] = s.t.live.criterion.t.budgets(
        log.read_text(errors="replace"), arm, adapter=True
    )
    verify()
    tmp = file.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    scores, _ = checked(arm, cap, tmp)
    tmp.replace(file)
    print(
        "Verified",
        arm,
        cap,
        {k: len(hits) for k, (_, hits) in scores.items()},
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
