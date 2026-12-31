"""Autonomous native catalog actions on static files and a single stage-aware union."""

import asyncio
import math
import subprocess
import sys
import time
from pathlib import Path

import dense_card_union as u
import dense_source_cross_report as cross
import mac_core
from binding_portable import checksum
from skills_probe import digest
from width_study import read

m, c, t = u.m, u.c, u.t
v = t.v.t
g = v.search.c.g
ROOT = u.ROOT / "actions"
CPP = Path(__file__).with_suffix(".cpp")
EXE, BUILD = u.ROOT / "engine", ROOT / "build.json"
STATIC, ALWAYS_C, ALWAYS_X, FORWARD, REVERSE, RESET = (
    "static",
    "always-c",
    "always-x",
    "forward",
    "reverse",
    "reset",
)
POLICIES = {
    STATIC: (0, 0),
    ALWAYS_C: (1, 1),
    ALWAYS_X: (2, 2),
    FORWARD: (2, 1),
    REVERSE: (1, 2),
    RESET: (0, 0),
}
FILES = (u.C, u.X, u.UNION, u.D, u.HEAL, u.LOW, u.DAMAGE)
ORDERS = ("first", "reverse")
BLOCK = 256 * 1320
HOST = 42 * BLOCK


def runtime():
    return {"native": m.p.runtime(), "cpp": checksum(CPP)}


def built(path=BUILD):
    value = c.load(path, runtime())
    if value != {"engine": checksum(EXE)}:
        raise ValueError("Wrong binary")
    return value


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    m.p.p.BUILD.build(CPP, EXE)
    if subprocess.check_output([str(EXE)], env=m.p.env()) != b"Ready\n":
        raise ValueError("Bad engine")
    c.save(BUILD, runtime(), {"engine": checksum(EXE)}, built)


def marker(arm, year=False):
    if arm not in FILES:
        raise ValueError("Unknown file")
    return ROOT / (("year-" if year else "") + arm + ".json")


def policies(arm):
    return tuple(POLICIES) if arm == u.UNION else (STATIC,)


def switch_spec(contrast, two, keeps):
    rows = ["4"]
    for wide in (sorted(set(two) - set(contrast)), sorted(set(contrast) - set(two))):
        if len(wide) != 2:
            raise ValueError("Wrong stage change")
        for layer in wide:
            gone = sorted(set(range(33)) - set(keeps[layer]))
            if len(gone) != 10:
                raise ValueError("Wrong selection")
            rows.append(" ".join(map(str, [layer, *gone])))
    return "\n".join(rows) + "\n"


def config(arm, year=False):
    info = u.verify(arm)
    switch = "0\n"
    if arm == u.UNION:
        base = u.d.base_layers()
        other = m.frozen()[0][m.TWO]
        if sorted(set(base) | set(other)) != info["layers"]:
            raise ValueError("Missing union layer")
        switch = switch_spec(base, other, u.p.keep_ids())
    return {
        "code": checksum(Path(__file__)),
        "build": built(),
        "runtime": runtime(),
        "template": checksum(Path(mac_core.__file__)),
        "environment": [checksum(Path(mod.__file__)) for mod in (g.e, g, g.t.task)],
        "snapshot": digest(read(g.h.x.h.SNAPSHOT)),
        "panels": digest([g.t.task.panel(), g.panel()]),
        "file": arm,
        "model": info["model"],
        "adapter": info["adapter"],
        "bytes": info["bytes"],
        "parameters": info["parameters"],
        "switch": switch,
        "mode": "direct",
        "panel": "year" if year else "direct",
        "transfer": [v.search.season.seal(), checksum(Path(v.search.season.__file__))]
        if year
        else None,
        "budget": 24,
        "batch": 12,
    }


def action(line):
    label, n, flag, raw = line.split()
    count = int(n)
    if (
        label != "ACTION"
        or flag not in ("0", "1")
        or not 1 <= count <= 24
        or (flag == "0" and (count != 24 or raw != "-"))
    ):
        raise ValueError("Invalid response")
    return (
        (
            ""
            if raw == "-"
            else bytes.fromhex(raw).decode("utf-8", errors="replace").strip()
        ),
        count,
        flag == "1",
    )


def prompt(system, question):
    return mac_core.render(system, question).encode().hex()


class Engine:
    def __init__(self, proc, spec):
        self.proc = proc
        self.current = 0
        self.times = []
        self.send(spec)
        ready = self.get().split()
        if ready != ["READY", str(0 if spec == "0\n" else HOST)]:
            raise ValueError("Gate allocation mismatch")
        self.memory = int(ready[1])
        g.e.pr.check_template(self)

    def send(self, s):
        self.proc.stdin.write(s)
        self.proc.stdin.flush()

    def get(self):
        line = self.proc.stdout.readline()
        if not line:
            raise ValueError("Unexpected engine stop")
        return line.strip()

    def tokens(self, system, q):
        self.send("T " + prompt(system, q) + "\n")
        tag, *tokens = self.get().split()
        if tag != "TOKENS":
            raise ValueError("No token check")
        return list(map(int, tokens))

    def set(self, mode):
        if mode == self.current:
            return
        self.send(f"M {mode}\n")
        label, reported, ns = self.get().split()
        if label != "MODE" or int(reported) != mode or int(ns) <= 0:
            raise ValueError("Mode mismatch")
        self.current = mode
        self.times.append(int(ns))

    def batch(self, requests):
        self.send(
            f"G {len(requests)}\n"
            + "\n".join(prompt(*entry) for entry in requests)
            + "\n"
        )
        return [action(self.get()) for _ in requests]


class Policy:
    def __init__(self, engine, role, order):
        self.engine = engine
        self.schedule = POLICIES[role]
        self.reverse = order == ORDERS[1]
        self.turn = 0
        self.seconds = 0.0
        self.tokens = 0

    def generate(self, requests, limit):
        if limit != 24 or self.turn >= 3 or not requests:
            raise ValueError("Invalid call budget")
        start = time.perf_counter()
        self.engine.set(self.schedule[int(self.turn > 0)])
        self.turn += 1
        active = requests[::-1] if self.reverse else requests
        answers = []
        for j in range(0, len(active), 12):
            answers.extend(self.engine.batch(active[j : j + 12]))
        self.seconds += time.perf_counter() - start
        self.tokens += sum(x[1] for x in answers)
        return answers[::-1] if self.reverse else answers


def collect(engine, role, order, year=False):
    begin = len(engine.times)
    data = {}
    for key, bench in (("first", g.t.task), ("second", g)):
        policy = Policy(engine, role, order)
        rows = asyncio.run(
            v.search.season.evaluate(policy, "direct", label=key)
            if year
            else bench.evaluate(policy, "direct")
        )
        data[key] = {"rows": rows, "seconds": policy.seconds, "tokens": policy.tokens}
    engine.set(0)
    return {"data": data, "changes": engine.times[begin:]}


def wrap(cfg, rec):
    return {"config": cfg, "data": rec, "digest": digest(rec)}


def validate(cfg, results):
    arm = cfg["file"]
    by_role = results["runs"]
    if set(by_role) != set(policies(arm)) or results["working"] != (
        HOST if arm == u.UNION else 0
    ):
        raise ValueError("Missing policies")
    scores = {}
    for role, orders in by_role.items():
        if set(orders) != set(ORDERS):
            raise ValueError("Missing order")
        for order, info in orders.items():
            rec = info["data"]
            if rec["buffers"] != results["buffers"]:
                raise ValueError("Wrong memory")
            expected = (
                0
                if role in (STATIC, RESET)
                else 2
                if role in (ALWAYS_C, ALWAYS_X)
                else 5
            )
            if len(info["changes"]) != expected or any(
                type(ns) is not int or ns <= 0 for ns in info["changes"]
            ):
                raise ValueError("Wrong switch count")
            for key in ("first", "second"):
                panel = rec[key]
                if not math.isfinite(panel["seconds"]) or panel["tokens"] != sum(
                    n for q in panel["rows"] for _, _, n in q["actions"]
                ):
                    raise ValueError("Incorrect token costs")
            doc = wrap(cfg, rec)
            hits = v.groups(doc, cfg)
            if order == ORDERS[0]:
                scores[role] = hits, doc
            elif hits != scores[role][0] or v.replay(doc, "direct") != v.replay(
                scores[role][1], "direct"
            ):
                raise ValueError("Request order changed actions")
    if arm == u.UNION:

        def paths(key):
            return v.replay(scores[key][1], "direct")

        if paths(RESET) != paths(STATIC):
            raise ValueError("Union did not recover")
        for policy, opener, finisher in (
            (FORWARD, ALWAYS_X, ALWAYS_C),
            (REVERSE, ALWAYS_C, ALWAYS_X),
        ):
            cross.x.confirm(paths(opener), paths(policy), False)
            if cross.compare(paths(policy), paths(finisher))[2]:
                raise ValueError("Identical lookups diverged")
    return scores


def checked(arm, file=None, year=False):
    cfg = config(arm, year)
    results = c.load(file or marker(arm, year), cfg)
    return cfg, results, validate(cfg, results)


def run(arm, year=False):
    dst = marker(arm, year)
    if dst.exists():
        return checked(arm, year=year)
    cfg = config(arm, year)
    log = dst.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(EXE), *map(str, u.paths(arm))],
            env=m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            engine = Engine(proc, cfg["switch"])
            results = {"working": engine.memory, "runs": {}}
            for role in policies(arm):
                results["runs"][role] = {
                    order: collect(engine, role, order, year) for order in ORDERS
                }
                print("Ran", arm, role, flush=True)
            engine.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Failed shutdown")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Incomplete placement")
    buffers = t.p.budgets(text, t.b.DUAL, adapter=True)
    results["buffers"] = buffers
    for orders in results["runs"].values():
        for value in orders.values():
            value["data"]["buffers"] = buffers
    validated = validate(cfg, results)
    c.save(dst, cfg, results, lambda path: checked(arm, path, year))
    print(
        "Verified",
        arm,
        {
            role: len(hits["Both Search" if year else "search"])
            for role, (hits, _) in validated.items()
        },
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*m.rank.g.c.d.job().command[:-2], "dense_card_engine.py")
    yield Work("card-union-build", BUILD, (*cmd, "build"), (m.READY,))
    for arm in FILES:
        needs = [BUILD, u.DONE]
        if arm == u.UNION:
            needs.extend([marker(u.C), marker(u.X)])
        yield Work("card-union-" + arm, marker(arm), (*cmd, arm), tuple(needs))


def transfers():
    from campaign import Work

    cmd = (*m.rank.g.c.d.job().command[:-2], "dense_card_engine.py")
    for arm in (u.UNION, u.D, u.HEAL, u.LOW, u.DAMAGE):
        yield Work(
            "card-year-" + arm,
            marker(arm, True),
            (*cmd, arm, "year"),
            (
                marker(arm),
                v.search.season.marker("teacher"),
                v.search.season.marker("teacher-work"),
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build() if sys.argv[1] == "build" else run(
            sys.argv[1], sys.argv[2:] == ["year"]
        )
