"""Reload each output-factor edit and compare decisions on unused names."""

import math
import subprocess
import sys
from pathlib import Path

import dense_card_engine as e
import dense_month_edit as edit
from binding_portable import checksum
from width_study import read

m, u, c = edit.m, edit.u, edit.c
ROOT = edit.ROOT / "trial"


def marker(k, arm):
    edit.adapter(k, arm)
    return ROOT / f"{k}-{arm}.json"


def layout(k, arm):
    info = u.verify(k)
    rec = edit.checked()[k]
    paths = u.paths(k)[0], edit.adapter(k, arm)
    adapter = checksum(paths[1])
    if adapter != (
        info["adapter"] if arm in (edit.BASE, edit.RESET) else rec["edits"][arm][0]
    ):
        raise ValueError("Wrong adapter")
    return {
        "driver": checksum(Path(__file__)),
        "edits": read(edit.INDEX)["digest"],
        "engine": checksum(Path(e.__file__)),
        "build": e.built(),
        "runtime": e.runtime(),
        "parser": checksum(Path(m.o.b.__file__)),
        "template": checksum(Path(e.mac_core.__file__)),
        "file": k,
        "arm": arm,
        "adapter": adapter,
        **{key: info[key] for key in ("model", "parameters", "bytes")},
    }, paths


def summarize(batch, rows):
    results = [m.o.b.score(q, r, 24) for q, r in zip(batch, rows, strict=True)]
    hits, cited, pairs, groups = set(), set(), set(), set()
    index = {q["key"]: v for q, v in zip(batch, results, strict=True)}
    if len(index) != 384 or len(batch) != 384:
        raise ValueError("Missing questions")
    for key, (_, grounded, correct) in index.items():
        if grounded:
            cited.add(key)
        if correct:
            hits.add(key)
        i, flip, reverse, chosen, above, step = key
        if chosen or not correct:
            continue
        if index[m.partner(key, m.MONTH)][2]:
            pairs.add((i, flip, reverse, above, step))
    for i, flip, _, _, step in pairs:
        if all((i, flip, j, h, step) in pairs for j in (0, 1) for h in (0, 1)):
            groups.add((i, flip, step))
    return hits, cited, pairs, groups


def validate(batch, data, prior=None):
    if (
        set(data["buffers"]) != {"model", "adapter", "KV", "compute"}
        or any(not 0 < x < math.inf for x in data["buffers"].values())
        or set(data["runs"]) != set(e.ORDERS)
    ):
        raise ValueError("Missing runs")
    first = data["runs"][e.ORDERS[0]]["rows"]
    if prior is not None and first != prior:
        raise ValueError("Rollback changed decisions")
    for record in data["runs"].values():
        if (
            record["rows"] != first
            or record["tokens"] != sum(r[1] for r in first)
            or not 0 < record["seconds"] < math.inf
            or any(n < 1 or (not done and (text or n != 24)) for text, n, done in first)
        ):
            raise ValueError("Order or costs changed")
    return summarize(batch, first)


def questions():
    return [item for group, _ in m.checked()[16:] for item in group]


def checked(k, arm, path=None):
    cfg = layout(k, arm)[0]
    data = c.load(path or marker(k, arm), cfg)
    prior = None
    if arm == edit.RESET or (
        arm in edit.CHANGES and edit.checked()[k]["edits"][arm][1] == 0
    ):
        prior = checked(k, edit.BASE)[1]["runs"][e.ORDERS[0]]["rows"]
    return cfg, data, validate(questions(), data, prior)


def run(k, arm):
    dst = marker(k, arm)
    if dst.exists():
        return checked(k, arm)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg, paths = layout(k, arm)
    qs = questions()
    requests = [(q["system"], q["user"]) for q in qs]
    ids = [seq for _, raw in m.checked()[16:] for seq in raw]
    log = dst.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(e.EXE), *map(str, paths)],
            env=e.m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            runner = e.Engine(proc, "0\n")
            if [runner.tokens(*q) for q in requests] != ids:
                raise ValueError("Changed tokenization")
            results = {}
            for order in e.ORDERS:
                model = e.Policy(runner, e.STATIC, order)
                rows = [list(v) for v in model.generate(requests, 24)]
                results[order] = {
                    "rows": rows,
                    "seconds": model.seconds,
                    "tokens": model.tokens,
                }
            runner.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Native shutdown failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong placement")
    data = {"runs": results, "buffers": e.t.p.budgets(text, e.t.b.DUAL, adapter=True)}
    summary = validate(qs, data)
    c.save(dst, cfg, data, lambda path: checked(k, arm, path))
    print("Verified", k, arm, "complete sets", len(summary[-1]), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "month-edit", edit.INDEX, ("./run-block-cut", "--month-edit"), (edit.d.TEST,)
    )
    cmd = (*e.m.rank.g.c.d.job().command[:-2], "dense_month_trial.py")
    for arm in edit.ARMS:
        for k in edit.FILES:
            deps = [edit.INDEX, e.BUILD]
            if k != u.D:
                deps.append(marker(u.D, arm))
            if arm != edit.BASE:
                deps.append(marker(k, edit.BASE))
            if arm == edit.RESET:
                deps.extend(marker(k, q) for q in edit.CHANGES)
            yield Work(f"month-{k}-{arm}", marker(k, arm), (*cmd, k, arm), tuple(deps))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
