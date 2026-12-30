"""Compare full autonomous reasoning under separate prefill and constant decode width."""

import os
import subprocess
import sys
from pathlib import Path

import dense_batch_path as p
from binding_portable import checksum
from compact_lora_trial import budgets
from skills_probe import digest
from width_study import read

c, b, h, live = p.c, p.b, p.b.h, p.b.live
ORDERS = (b.FIRST, b.CHANGED)
ROOT = p.ROOT / "parallel"
CPP = Path(__file__).with_suffix(".cpp")
EXE, READY = ROOT / "parallel", ROOT / "build.json"


def env():
    return {
        **os.environ,
        "LD_LIBRARY_PATH": str(p.CUDA)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }


def runtime():
    if (
        live.BATCH != 12
        or live.BUDGET != 768
        or (live.reserve.CAP, live.reserve.END, live.reserve.LIMIT)
        != (741, [35, 6566, 1058], 24)
    ):
        raise ValueError("Different controller")
    return {
        "driver": checksum(Path(__file__)),
        "source": checksum(CPP),
        "library": p.runtime(),
        "scorer": checksum(Path(live.__file__)),
        "order_driver": checksum(Path(b.__file__)),
    }


def built(file=READY):
    cfg = c.load(file, runtime())
    if cfg != {"binary": checksum(EXE)}:
        raise ValueError("Changed runner")
    return cfg


def build():
    if READY.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    p.BUILD.build(CPP, EXE)
    if subprocess.check_output([str(EXE)], env=env(), text=True) != "Policy checked\n":
        raise ValueError("Unverified policy")
    c.save(READY, runtime(), {"binary": checksum(EXE)}, built)


def marker(arm):
    b.source(arm)
    return ROOT / (arm + ".json")


def layout(arm, panel=None):
    panel = panel or h.dataset()
    ids = {(live.DIRECT, q.prompt): i for i, q in enumerate(panel[0][0])}
    if len(ids) != 224:
        raise ValueError("Duplicate question")
    native = built()
    views = {}
    for mode in ORDERS:
        prev, inputs, ig = b.setup(arm, mode, panel)
        doc = read(b.marker(arm, mode))
        b.results(doc, prev, inputs, ig)
        cfg = {
            k: prev[k]
            for k in (
                "mode",
                "model",
                "adapter",
                "cases",
                "layouts",
                "inputs",
                "budget",
                "batch",
                "controller",
            )
        }
        cfg.update(
            role="parallel-" + arm + "-" + mode, server=doc["checksum"], native=native
        )
        live.verify_panel_inputs(cfg, inputs)
        views[mode] = (cfg, inputs, ig)
    a, z = (views[k][0] for k in ORDERS)
    if any(
        a[key] != z[key]
        for key in ("model", "adapter", "inputs", "budget", "controller")
    ):
        raise ValueError("Changed experiment")
    model = b.t.a.p.paths(b.K)[0]
    adapter = b.source(arm).adapter(b.K, arm)
    cfg = {
        "runtime": runtime(),
        "plans": {key: v[0] for key, v in views.items()},
        "probe": [read(p.marker(arm, j))["digest"] for j in p.DRAWS],
        "bytes": model.stat().st_size + adapter.stat().st_size,
        "teacher": read(h.marker(h.TEACHER))["checksum"],
    }
    return cfg, views, ids, model, adapter


def prediction(line):
    tag, state, used, done, difference, hexadecimal = line.split()
    n, diff = int(used), int(difference)
    if (
        tag != "FINAL"
        or state not in ("closed", "early", "limit")
        or done not in ("0", "1")
        or not 1 <= n <= 768
        or (state == "limit" and n <= 744)
        or not -1 <= diff <= 768
        or (done == "0" and hexadecimal != "-")
    ):
        raise ValueError("Invalid response")
    pred = (
        ""
        if hexadecimal == "-"
        else bytes.fromhex(hexadecimal).decode(errors="replace").strip()
    )
    return live.reserve.Reply(pred, n, done == "1", state), diff


def collect(proc, ids, mode, cfg, inputs):
    qs, games, mapping = inputs
    changes = {}

    def batch(requests):
        entries = []
        for key in requests:
            tokens = mapping[key]
            entries.append(" ".join(map(str, [ids.get(key, -1), len(tokens), *tokens])))
        proc.stdin.write(
            f"{ORDERS.index(mode)} {len(entries)}\n" + "\n".join(entries) + "\n"
        )
        proc.stdin.flush()
        replies = []
        for key in requests:
            reply, delta = prediction(proc.stdout.readline())
            if mode == b.CHANGED and key in ids:
                if delta < 0 or ids[key] in changes:
                    raise ValueError("Missing comparison")
                changes[ids[key]] = delta
            elif delta != -1:
                raise ValueError("Unexpected comparison")
            replies.append(reply)
        return replies

    data = {"plan": cfg, "digest": digest(qs), "calls": [], "rows": []}
    engine = live.Timed(batch, live.BATCH, data["calls"])
    for i in range(0, len(qs), live.BATCH):
        group = qs[i : i + live.BATCH]
        out = engine.generate([(live.DIRECT, q.prompt) for q in group], live.BUDGET)
        for q, (text, n, done) in zip(group, out, strict=True):
            data["rows"].append(
                {
                    "uid": q.uid,
                    "domain": q.domain,
                    "done": done,
                    "length": n,
                    "pred": text,
                    "correct": done and text.casefold() == q.answer.casefold(),
                }
            )
        print("Verified responses", mode, len(data["rows"]), flush=True)
    data["games"] = live.play(engine, games, budget=live.BUDGET, record_final=True)
    if mode == b.CHANGED:
        data["divergence"] = [changes[i] for i in range(len(qs))]
    return data


def checked(arm, file=None, setup=None):
    cfg, views, *_ = setup or layout(arm)
    data = c.load(file or marker(arm), cfg)
    if set(data) != set(ORDERS):
        raise ValueError("Missing run")
    results = {mode: b.results(data[mode], *views[mode]) for mode in ORDERS}
    diffs = data[b.CHANGED]["divergence"]
    if len(diffs) != 224 or not all(type(x) == int and 0 <= x <= 768 for x in diffs):
        raise ValueError("Bad trajectory totals")
    for q, first in zip(views[b.FIRST][1][0], diffs, strict=True):
        old, new = (results[mode][1][q.uid] for mode in ORDERS)
        if not first and old != new:
            raise ValueError("Answer changed without a token change")
        if first > max(old[0]["length"], new[0]["length"]):
            raise ValueError("Divergence past response")
    return results, data


def run(arm):
    dest = marker(arm)
    setup = layout(arm)
    if dest.exists():
        return checked(arm, setup=setup)
    cfg, views, ids, model, adapter = setup

    def verify():
        plan = views[b.FIRST][0]
        if (
            checksum(model) != plan["model"]
            or checksum(adapter) != plan["adapter"]
            or built() != plan["native"]
            or cfg["runtime"] != runtime()
        ):
            raise ValueError("Changed deployment")

    verify()
    log = dest.with_suffix(".log")
    data = {}
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(EXE), str(model), str(adapter)],
            env=env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            if proc.stdout.readline().strip() != "READY":
                raise ValueError("Startup failed")
            for mode in ORDERS:
                plan, inputs, _ = views[mode]
                data[mode] = collect(proc, ids, mode, plan, inputs)
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Incomplete run")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Unexpected placement")
    for panel in data.values():
        panel["buffers"] = budgets(text, arm, adapter=True)
        panel["checksum"] = digest(panel)
    verify()
    c.save(dest, cfg, data, lambda z: checked(arm, z, setup))
    print(
        "Verified parallel",
        arm,
        "changed trajectories",
        sum(bool(v) for v in data[b.CHANGED]["divergence"]),
        flush=True,
    )


def jobs():
    from campaign import Work

    base = (*c.d.job().command[:-2], "dense_parallel.py")
    yield Work("parallel-build", READY, (*base, "build"))
    for arm in b.ARMS:
        yield Work(
            "parallel-stability-" + arm,
            marker(arm),
            (*base, arm),
            (READY, *(p.marker(arm, d) for d in p.DRAWS)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
