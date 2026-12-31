"""Compare physical teacher writes on judgments, month swaps and autonomous searches."""

import math
import subprocess
import sys
from pathlib import Path

import dense_deliberation_cases as cold
import dense_deliberation_fit as fit
import dense_month_trial as month
from binding_portable import checksum
from width_study import read

d, b, c = fit.d, fit.b, fit.c
e, u = d.e, d.u
BOUND, TRANSFER = PANELS = ("comparisons", "transfer")
FIRST = e.ORDERS[0]


def marker(k, arm, panel):
    if k not in d.FILES or arm not in fit.ARMS or panel not in PANELS:
        raise ValueError("Unknown trial")
    return d.ROOT / k / panel / (arm + ".json")


def layout(k, arm, panel):
    marker(k, arm, panel)
    info, paths = d.base(k)
    exports = fit.checked(k)["files"]
    if arm in exports:
        record = exports[arm]
        if record["model"] != info["model"]:
            raise ValueError("Wrong parent")
        paths = (paths[0], fit.path(k, arm))
    else:
        record = info
    cfg = e.config(u.D)
    cfg.update(
        study=checksum(Path(__file__)),
        file=f"{k}-{arm}",
        source=k,
        rule=arm,
        test=panel,
        fits=read(fit.marker(k))["digest"],
        boundary=read(b.cases.READY)["digest"],
        validation=[
            checksum(Path(m.__file__)) for m in (b, b.cases, month, month.m, cold)
        ],
        months=read(month.m.READY)["digest"],
        **{key: record[key] for key in ("model", "adapter", "parameters", "bytes")},
    )
    if (
        cfg["switch"] != "0\n"
        or sum(path.stat().st_size for path in paths) != cfg["bytes"]
    ):
        raise ValueError("Wrong deployment size")
    return cfg, paths


def validate(cfg, data, prior=None):
    if cfg["test"] == BOUND:
        prev = prior["trials"][FIRST]["rows"] if prior else None
        return {"boundary": b.validate({"arm": cfg["rule"]}, data, prev)[FIRST]}
    if data["catalog"]["buffers"] != data["buffers"]:
        raise ValueError("Wrong resident memory")
    prev = prior["runs"][FIRST]["rows"] if prior else None
    scores = month.validate(month.questions(), data, prev)
    hits, doc = e.validate(cfg, data["catalog"])[e.STATIC]
    if prior and any(
        doc["data"][j]["rows"]
        != prior["catalog"]["runs"][e.STATIC][FIRST]["data"][j]["rows"]
        for j in ("first", "second")
    ):
        raise ValueError("Autonomous actions did not repeat")
    cold_runs = data["cold"]
    if set(cold_runs) != set(e.ORDERS):
        raise ValueError("Missing transfer order")
    first = cold_runs[FIRST]["rows"]
    for item in cold_runs.values():
        if (
            item["rows"] != first
            or not 0 < item["seconds"] < math.inf
            or item["tokens"] != sum(v[1] for v in first)
            or any(n < 1 or (not done and (text or n != 24)) for text, n, done in first)
        ):
            raise ValueError("Changed transfer replies")
    if prior and "cold" in prior and first != prior["cold"][FIRST]["rows"]:
        raise ValueError("Temperature rollback failed")
    return {"month": scores, "cold": cold.assess(first, 24), **hits}


def checked(k, arm, panel, path=None):
    cfg = layout(k, arm, panel)[0]
    data = c.load(path or marker(k, arm, panel), cfg)
    prior = None
    if arm == fit.RESET:
        prior = checked(k, fit.BASE, panel)[1]
    if k == u.UNION and arm == fit.BASE:
        if panel == BOUND:
            prior = b.checked(k)[1]
        else:
            prior = {**month.checked(k, month.edit.BASE)[1], "catalog": e.checked(k)[1]}
    return cfg, data, validate(cfg, data, prior)


def collect(engine, panel):
    if panel == BOUND:
        requests = b.prompts()
        if [engine.tokens(*q) for q in requests] != [x for x, _ in b.cases.checked()]:
            raise ValueError("Changed comparison prompts")
        return {
            "trials": {
                order: b.trial(e.Policy(engine, e.STATIC, order), requests, 24)
                for order in e.ORDERS
            }
        }
    requests = [(q["system"], q["user"]) for q in month.questions()]
    if [engine.tokens(*q) for q in requests] != [
        s for _, xs in month.m.checked()[16:] for s in xs
    ]:
        raise ValueError("Changed transfer questions")

    def replies(inputs):
        runs = {}
        for order in e.ORDERS:
            policy = e.Policy(engine, e.STATIC, order)
            rows = [list(v) for v in policy.generate(inputs, 24)]
            runs[order] = {
                "rows": rows,
                "tokens": policy.tokens,
                "seconds": policy.seconds,
            }
        return runs

    fresh = cold.prompts()
    cold.check([engine.tokens(*q) for q in fresh])
    runs = replies(requests)
    temperatures = replies(fresh)
    outputs = {order: e.collect(engine, e.STATIC, order) for order in e.ORDERS}
    return {
        "runs": runs,
        "cold": temperatures,
        "catalog": {"working": engine.memory, "runs": {e.STATIC: outputs}},
    }


def run(k, arm, panel):
    dst = marker(k, arm, panel)
    if dst.is_file():
        return checked(k, arm, panel)
    cfg, files = layout(k, arm, panel)
    dst.parent.mkdir(exist_ok=True, parents=True)
    log = dst.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(e.EXE), *map(str, files)],
            env=e.m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            engine = e.Engine(proc, cfg["switch"])
            data = collect(engine, panel)
            engine.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Native shutdown failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong deployment")
    buffers = e.t.p.budgets(text, e.t.b.DUAL, adapter=True)
    data["buffers"] = buffers
    if panel == TRANSFER:
        data["catalog"]["buffers"] = buffers
        for run in data["catalog"]["runs"][e.STATIC].values():
            run["data"]["buffers"] = buffers
    c.save(dst, cfg, data, lambda file: checked(k, arm, panel, file))
    print("Verified complete responses", k, arm, panel, flush=True)


def jobs(panel):
    from campaign import Work

    cmd = (*d.CMD[:-1], "dense_deliberation_trial.py")
    for arm in fit.ARMS:
        for k in d.FILES:
            needs = [fit.marker(k), e.BUILD, b.marker(u.UNION), month.m.READY]
            if arm != fit.BASE:
                needs.append(marker(k, fit.BASE, panel))
            if arm == fit.RESET:
                needs.extend(marker(k, a, panel) for a in fit.CHANGED)
            if panel == TRANSFER:
                needs.extend(
                    (
                        marker(k, arm, BOUND),
                        month.marker(u.UNION, month.edit.BASE),
                        e.marker(u.UNION),
                    )
                )
            yield Work(
                f"verdict-{panel}-{k}-{arm}",
                marker(k, arm, panel),
                (*cmd, k, arm, panel),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
