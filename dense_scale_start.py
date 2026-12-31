"""Measure and intervene on the first work step without storing work content."""

import math
import sys
from pathlib import Path
from time import monotonic

import dense_scale_transfer as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

v = t.r.origin
s, c, j = t.s, t.c, t.j
reserve = v.reserve
ROOT = t.ROOT / "start"
SCRIPT = Path(__file__)
NATIVE, SPLIT, ONE, LONG, BACK = ARMS = ("native", "split", "one", "sixteen", "restore")
CONTROL = {SPLIT: (1, ()), ONE: (1, (2,)), LONG: (16, (2, 35))}


def marker(m):
    if m not in ARMS:
        raise ValueError("Unexpected timing control")
    return ROOT / (m + ".json")


def config(m):
    prev = t.student()
    return {
        "driver": checksum(SCRIPT),
        "deploy": prev.setup(c.BASE, t.LONG)[0],
        "prefix": read(prev.marker(t.REF))["digest"],
        "replay": read(prev.marker(c.BASE, t.LONG))["digest"],
        "rollback": read(prev.marker(c.RESET, t.LONG))["digest"],
        "mode": m,
    }


class Start:
    """Split off exactly one prefix batch. Never change later generation."""

    def __init__(self, engine, mode):
        self.engine = engine
        self.decode = engine.decode
        self.n, self.banned = CONTROL[mode]
        self.used = False

    def complete(self, prompts, limit):
        if self.used:
            return self.engine.complete(prompts, limit)
        self.used = True
        if limit != reserve.CAP:
            raise ValueError("Wrong first phase")
        if self.banned:
            response = self.engine.client.request(
                "/completion",
                {
                    "prompt": prompts,
                    "temperature": 0,
                    "n_predict": self.n,
                    "return_tokens": True,
                    "cache_prompt": True,
                    "seed": 1917,
                    "logit_bias": [[k, False] for k in self.banned],
                },
                timeout=360,
            )
            first = response if isinstance(response, list) else [response]
        else:
            first = self.engine.complete(prompts, self.n)
        todo = []
        for i, r in zip(range(len(prompts)), first, strict=True):
            if (
                r["index"] != i
                or r["truncated"]
                or r["tokens_predicted"] != self.n
                or len(r["tokens"]) != self.n
                or any(
                    k in self.banned or type(k) != int or k not in range(131072)
                    for k in r["tokens"]
                )
            ):
                raise ValueError("Bad initial prefix")
            if r["stop_type"] == "limit" and 2 not in r["tokens"]:
                todo.append(i)
            elif not (r["stop_type"] == "eos" and r["tokens"] == [2]):
                raise ValueError("Unexpected prefix stop")
        if todo:
            batch = [prompts[i] + first[i]["tokens"] for i in todo]
            suffix = self.engine.complete(batch, limit - self.n)
            for slot, (i, r) in enumerate(zip(todo, suffix, strict=True)):
                if (
                    r["index"] != slot
                    or r["tokens_predicted"] != len(r["tokens"])
                    or len(r["tokens"]) > limit - self.n
                ):
                    raise ValueError("Reordered continuation")
                seq = first[i]["tokens"] + r["tokens"]
                first[i] = {
                    **r,
                    "index": i,
                    "tokens": seq,
                    "tokens_predicted": len(seq),
                }
        return first


def work(reply, trace):
    pos = trace.index(35)
    extra = int(reply.state == "early")
    if (
        len(trace) + extra != reply.tokens
        or pos > reserve.CAP
        or reply.state == "limit"
        and pos != reserve.CAP
    ):
        raise ValueError("Work split changed")
    if reply.state != "closed" and trace[pos : pos + len(reserve.END)] != reserve.END:
        raise ValueError("Missing scheduled answer")
    return pos


def decode(client, m, qs, ids):
    direct = v.e.pr.Portable(client, v.SLOTS, "direct")
    thinking = v.e.pr.Portable(client, v.SLOTS, "deliberating")
    rows, lengths = [], []
    for i in range(0, len(qs), v.SLOTS):
        batch = ids[i : i + v.SLOTS]
        traces = []
        engine = Start(thinking, m) if m in CONTROL else thinking
        replies = reserve.generate(
            engine, direct, [seq[:-3] for seq in batch], traces=traces
        )
        for q, r, path in zip(qs[i : i + v.SLOTS], replies, traces, strict=True):
            rows.append(
                [q.uid, r.text.strip() if r.done else "", r.tokens, r.done, r.state]
            )
            lengths.append(work(r, path))
        if len(rows) % 96 == 0:
            print("Verified work lengths", m, len(rows), flush=True)
    return rows, lengths


def checked(m, file=None):
    p = t.student()
    data = j.c.load(file or marker(m), config(m))
    qs = t.panel().study()[s.TEST]
    rows = v.validate(qs, data["rows"], reserve.BUDGET)
    if (
        data["inputs"] != digest(p.inputs())
        or not 0 < data["seconds"] < 7200
        or not math.isfinite(data["seconds"])
        or not 0 < sum(data["buffers"].values()) < 1e6
    ):
        raise ValueError("Bad runtime or prefix identity")
    for entry, n in zip(rows, data["work"], strict=True):
        if (
            type(n) != int
            or not 0 <= n <= reserve.CAP
            or n >= entry[2]
            or (m == LONG and n < 16)
            or (m == ONE and entry[4] == "early" and n == 0)
        ):
            raise ValueError("Bad work length")
        if entry[4] == "limit" and n != reserve.CAP:
            raise ValueError("Wrong forced length")
    if m in (NATIVE, BACK) and rows != p.checked(c.BASE, t.LONG)["rows"]:
        raise ValueError("Original replies changed")
    if m == BACK and data["work"] != checked(NATIVE)["work"]:
        raise ValueError("Work length changed on rollback")
    return data


def run(m):
    dest = marker(m)
    if dest.is_file():
        return checked(m)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(m)
    p = t.student()
    p.checked(c.RESET, t.LONG)
    qs = t.panel().study()[s.TEST]
    ids = p.inputs()
    width, ref, paths = t.deployment(c.BASE)
    v.t.a.verify(ref, paths)
    model, adapter = paths
    log = dest.with_suffix(".log")
    with (
        log.open("w") as stream,
        v.e.server(
            model,
            str(v.t.t.search.c.m.runtime.SERVER),
            slots=v.SLOTS,
            log=stream,
            context_per_slot=v.e.pr.CONTEXT,
            show_buffers=True,
            adapter=adapter,
        ) as client,
    ):
        v.e.pr.check_template(client)
        v.t.t.search.criterion.verify_adapter(client, adapter)
        if any(
            client.tokens(t.panel().SYSTEM, qs[i].prompt) != ids[s.TEST][i]
            for i in range(0, len(qs), 47)
        ):
            raise ValueError("Different prompts")
        start = monotonic()
        rows, worklen = decode(client, m, qs, ids[s.TEST])
        elapsed = monotonic() - start
        v.t.t.search.criterion.verify_adapter(client, adapter)
    v.t.a.verify(ref, paths)
    data = {
        "inputs": digest(ids),
        "rows": rows,
        "work": worklen,
        "seconds": elapsed,
        "buffers": v.t.t.search.criterion.t.budgets(
            log.read_text(errors="replace"), width, adapter=True
        ),
    }
    j.c.save(dest, cfg, data, lambda f: checked(m, f))
    print("Audited start", m, len(rows), sum(worklen), round(elapsed, 2), flush=True)


def jobs():
    from campaign import Work

    deps = [t.student().marker(c.RESET, t.LONG), t.teacher().marker(s.TEST)]
    for m in ARMS:
        yield Work(
            "work-onset-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
