"""Frozen, out-of-sample test of channel identities and refitting."""

import argparse
from functools import lru_cache

import deletion_cost as d
import exchange_answers as e
import reasoning_guard as guard
import selection_matched as skill
import work_repeat as repeat
from inquiry import write
from skills_probe import digest
from width_study import read

live = e.live
ROOT = d.t.ROOT / "rank-replication"
INPUTS = ROOT / "tokens.json"
SEED = 8177431
TASKS = "74c1c517c36447413d3710fd051d23977ee59bbd0382399753db629235afd09d"
PINNED = "52024333a0908f6b3430fda5690a34be71b9b6102d94742664f90a956d505d5e"


def names(width):
    raw, matched, repack = d.controls(width)
    return {
        "Intact": e.z.t.INTACT,
        "Block cut": d.r.pg.base(width),
        "Earlier block fit": d.r.keys(width)[1],
        "Block repack": repack,
        "Matched block fit": matched,
        "Individual repack": raw,
        "Individual fit": d.key(width, "impact"),
    }


def deployments(n):
    files = names(n)
    return tuple(
        files[key]
        for key in (
            "Individual fit",
            "Matched block fit",
            "Block cut",
            "Earlier block fit",
            "Individual repack",
            "Block repack",
        )
    )


FILES = ("teacher", e.z.t.INTACT, *deployments(24), *deployments(14))


@lru_cache(maxsize=1)
def panel():
    questions, games = repeat.build_panel(SEED, ("AKT", "DLW"), "rank")
    if digest((questions, games)) != TASKS:
        raise ValueError("Changed replication tasks")
    earlier, old_games = repeat.panel()
    used = {text for group in e.s.p.panels() for pair in group for text, _, _ in pair}
    used.update(q.prompt for q in earlier)
    seeds = {e.s.SEED, *(v[0] for p in (skill.PANELS, e.x.PANELS) for v in p.values())}
    for seed in seeds:
        used.update(q.prompt for q in e.s.fresh(seed))
    if used & {q.prompt for q in questions}:
        raise ValueError("Question previously used for activation or scoring")
    if {g[0] for g in games} & {g[0] for g in old_games + guard.layouts()}:
        raise ValueError("Reused game keys")
    return questions, games


def validate(data):
    prompts = live.pr.prompts(*panel())
    if data["digest"] != PINNED or digest((prompts, data["ids"])) != PINNED:
        raise ValueError("Different question or game inputs")
    return dict(zip(prompts, data["ids"], strict=True))


def inputs():
    data = repeat.tokenize(panel())
    validate(data)
    write(INPUTS, data)


def marker(k):
    if k not in FILES:
        raise ValueError("Unregistered deployment")
    return ROOT / (k + ".json")


def spec(k):
    marker(k)
    qs, games = panel()
    plan = e.z.spec(k)
    if (
        k in d.t.FILES
        and d.t.role(k)[1] == "recode"
        and d.checked(k)["sha256"] != plan["model"]
    ):
        raise ValueError("Repack changed")
    return {
        **plan,
        "cases": digest(qs),
        "layouts": digest((live.GAME, games)),
        "inputs": PINNED,
        "seed": SEED,
    }


def checked(k):
    return repeat.summary(read(marker(k)), spec(k), tasks=panel())


def run(k):
    kwargs = {}
    if k in d.t.FILES:
        kwargs["model_path"] = d.t.path(k)
    elif k == e.z.t.INTACT:
        kwargs["model_path"] = d.t.b.o.path(d.t.b.SOURCE)
    cfg = spec(k)
    path = kwargs.get("model_path")
    if path and d.checksum(path) != cfg["model"]:
        raise ValueError("Changed model file")
    live.run_plan(
        marker(k), cfg, panel_inputs=(*panel(), validate(read(INPUTS))), **kwargs
    )
    checked(k)


def jobs():
    from campaign import Work

    yield Work(
        "rank-replication-inputs",
        INPUTS,
        ("./torch-run", "fresh_rank.py", "inputs"),
        (live.INPUTS,),
    )
    for k in FILES:
        requires = [INPUTS, e.marker(k)]
        if k == "teacher":
            start = ("./vllm-run", "memory_watch.py")
        else:
            start = ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
            requires.append(marker("teacher"))
            if k in d.t.FILES:
                n, _ = d.t.role(k)
                requires.extend((marker(e.z.t.INTACT), d.t.receipt(k)))
                if k in d.candidates(n):
                    requires.append(d.marker(k))
        yield Work(
            "rank-replication-" + k,
            marker(k),
            (*start, "fresh_rank.py", k),
            tuple(dict.fromkeys(requires)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", choices=("inputs", *FILES))
    key = parser.parse_args().file
    if key == "inputs":
        inputs()
    else:
        run(key)
