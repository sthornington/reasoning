"""ABA deployment comparisons on the same paired questions in two request orders."""

import random
import sys
from pathlib import Path

import dense_logic_time as timing
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, h, live = timing.t, timing.h, timing.live
K = t.a.WIDE
DUAL, JOINT = ARMS = (t.p.EDIT, t.m.JOINT)
FIRST, CHANGED, REPEAT = "first", "mixed", "replay"
ROOT = t.f.ROOT / "request-order"
SEEDS = (381719, 580433)


def source(arm):
    if arm not in ARMS:
        raise ValueError("Wrong arm")
    return t.t if arm == DUAL else t


def marker(arm, run):
    if run == FIRST:
        return source(arm).study.marker(K, arm, t.v.THINK)
    if run not in (CHANGED, REPEAT) or arm not in ARMS:
        raise ValueError("Invalid condition")
    return ROOT / (arm + "-" + run + ".json")


def indices(run):
    if run not in (CHANGED, FIRST, REPEAT):
        raise ValueError("Unknown run")
    a, b = list(range(224)), list(range(24))
    if run == CHANGED:
        for x, seed in zip((a, b), SEEDS, strict=True):
            random.Random(seed).shuffle(x)
    return a, b


def setup(arm, run, panel):
    study = source(arm).study
    name = study.key(K, arm)
    cfg = study.config(name, t.v.THINK, panel)
    ref = read(marker(arm, FIRST))
    if (
        cfg != ref["plan"]
        or cfg["budget"] != 768
        or cfg["batch"] != 12
        or live.BATCH != 12
        or live.pr.CONTEXT != 1536
        or cfg["mode"] != "reserve"
    ):
        raise ValueError("Changed reference")
    qs, games, mapping = panel[0]
    live.verify_panel_inputs(cfg, panel[0])
    io, ig = indices(run)
    inputs = ([qs[j] for j in io], [games[j] for j in ig], mapping)
    if len(qs) != len(io) or len(games) != len(ig):
        raise ValueError("Changing the panel")
    if run != FIRST:
        cfg = {
            **cfg,
            "role": "request-order-" + arm + "-" + run,
            "cases": digest(inputs[0]),
            "layouts": digest((live.GAME, inputs[1])),
            "order_driver": checksum(Path(__file__)),
            "ordering": digest((io, ig)),
            "parent_result": ref["checksum"],
            "server_sha": checksum(timing.SERVER),
            "live_controller": checksum(Path(live.__file__)),
        }
    live.verify_panel_inputs(cfg, inputs)
    return cfg, inputs, ig


def restore_games(rows, ig):
    if sorted(ig) != list(range(len(rows))) or [row["uid"] for row in rows] != list(
        map(str, range(len(rows)))
    ):
        raise ValueError("Invalid game order")
    return {str(i): {**row, "uid": str(i)} for row, i in zip(rows, ig, strict=True)}


def results(doc, cfg, inputs, ig):
    qs, games, _ = inputs
    _, paired, groups = live.check_panel(doc, cfg, qs, games)
    if set(groups) != set(h.repeat.DOMAINS) or {len(g) for g in groups.values()} != {
        16
    }:
        raise ValueError("Inconsistent pairs")
    scores = {d: {x for x in group if paired[x]} for d, group in groups.items()}
    scores["unaided"] = set.union(*(scores[d] for d in h.UNAIDED))
    games = restore_games(doc["games"], ig)
    scores["games"] = {j for j, g in games.items() if g["correct"]}
    calls = [record for _, batch in doc["calls"] for record in batch]
    rows = {
        r["uid"]: (r, c) for r, c in zip(doc["rows"], calls[: len(qs)], strict=True)
    }
    return scores, rows, games, calls[len(qs) :]


def checked(arm, run, panel, path=None):
    return results(read(path or marker(arm, run)), *setup(arm, run, panel))


def run_one(arm, run):
    dest = marker(arm, run)
    if run == FIRST:
        raise ValueError("Read-only reference")
    panel = h.dataset()
    if dest.exists():
        return checked(arm, run, panel)
    ref = checked(arm, FIRST, panel)
    cfg, inputs, _ = setup(arm, run, panel)
    adapter = source(arm).adapter(K, arm)
    model = t.a.p.paths(K)[0]

    def verify():
        if checksum(adapter) != cfg["adapter"] or checksum(model) != cfg["model"]:
            raise ValueError("Changed deployment")

    verify()
    ROOT.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".pending.json")
    live.run_plan(
        tmp,
        cfg,
        model_path=model,
        executable=timing.SERVER,
        adapter=adapter,
        panel_inputs=inputs,
    )
    verify()
    scores = checked(arm, run, panel, tmp)
    tmp.replace(dest)
    print(
        "Verified",
        arm,
        run,
        {d: len(j) for d, j in scores[0].items()},
        "identical" if ref == scores else "changed",
        flush=True,
    )


def jobs():
    from campaign import Work

    prior = tuple(marker(arm, FIRST) for arm in ARMS)
    for run in (CHANGED, REPEAT):
        for arm in ARMS:
            dest = marker(arm, run)
            yield Work(
                f"request-order-{arm}-{run}",
                dest,
                (*t.c.d.job().command[:-2], "dense_request_order.py", arm, run),
                prior,
            )
            prior = (dest,)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run_one(*sys.argv[1:])
