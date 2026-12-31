"""Measure the actual Joint checkpoint in matched contexts and on guard histories."""

import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import dense_action_capture as source
import dense_clutter_cases as cases
import dense_rebalance_teach as teach
from binding_portable import checksum
from skills_probe import digest
from width_study import read

parent, t, d = teach.parent, teach.t, source.d
GUIDED, PEAK, WIDE = FILES = ("guided-23", "peak-23", parent.KEY)
TRAIN = cases.TRAIN
PRIMARY = 3 * TRAIN
PROTECTED = 4 * TRAIN + d.GUARD
REPLAY = [i + j * TRAIN for j in range(3) for i in range(8)]
N = PRIMARY + PROTECTED + len(REPLAY)
SCRIPT = "dense_clutter_capture.py"


@lru_cache(maxsize=3)
def models(k):
    if k == GUIDED:
        return teach.stages(23)
    if k == WIDE:
        return parent.stages()
    if k == PEAK:
        a = parent.compact
        return a.f.ac, a.f, a.action, a
    raise ValueError("Unregistered deployment")


def requests():
    examples = cases.checked()
    tail = [q + [v] for q in examples[: 2 * TRAIN] for v in (cases.n.YES, cases.n.NO)]
    guard = d.prompts()[TRAIN:]
    prompts = examples + tail + guard
    if len(prompts) != PRIMARY + PROTECTED or len(set(map(tuple, prompts))) != len(
        prompts
    ):
        raise ValueError("Unexpected repeated history")
    for seq in prompts + [examples[i] for i in REPLAY]:
        yield seq, "-"


@lru_cache(maxsize=3)
def stage(k):
    original, fit, _, _ = models(k)
    cap = parent.isolated(source)
    cap.ROOT, cap.FILES = cases.ROOT, (k,)
    cap.requests = requests
    cap.N = N
    if cap.RUN.count("n==416") != 1 or cap.RUN.count("i<320?10:1") != 1:
        raise ValueError("Changed trajectory instrument")
    cap.RUN = cap.RUN.replace("n==416", f"n=={N}").replace("i<320?10:1", "1")
    previous = cap.config

    def weights(name):
        if k != name:
            raise ValueError("Changed deployment")
        base, (model, _) = original.prior.pack.verify(name)
        meta = fit.checked(k)["edits"][fit.JOINT]
        adapter = fit.path(k, fit.JOINT)
        if (
            meta["model"] != base["model"]
            or meta["bytes"] != model.stat().st_size + adapter.stat().st_size
        ):
            raise ValueError("Incorrect Joint model")
        return {**base, **meta}, (model, adapter)

    def shape(info):
        # Model parameter count excludes all adapters. The active last LoRA
        # has rank 32, while the previous projections retain rank four.
        width, count = source.shape(info)
        return width, count - (fit.RANK - 4) * (width + d.DIM)

    def config(name):
        cfg, files = previous(name)
        return {
            **cfg,
            "capture": checksum(Path(__file__)),
            "inputs_version": read(cases.READY)["digest"],
            "paired": digest(REPLAY),
            "joint": read(fit.marker(name))["digest"],
        }, files

    cap.config, cap.shape = config, shape
    cap.prior = SimpleNamespace(
        pack=SimpleNamespace(verify=weights, p=source.prior.pack.p)
    )
    return cap


def repeat(rows):
    if len(rows) != N or any(
        rows[i][2:] != rows[j][2:] for j, i in enumerate(REPLAY, N - len(REPLAY))
    ):
        raise ValueError("Changed paired logits")


def check(k):
    cap = stage(k)
    data = cap.checked(k)
    repeat(data["records"])
    size = (read(cap.marker(k))["config"]["width"] + d.DIM) * 4
    with cap.trace(k).open("rb") as fp:
        for j, i in enumerate(REPLAY, N - len(REPLAY)):
            fp.seek(i * size)
            a = fp.read(size)
            fp.seek(j * size)
            if len(a) != size or fp.read(size) != a:
                raise ValueError("Changed paired features")
    return data


def jobs():
    from campaign import Work

    yield Work(
        "clutter-inputs",
        cases.READY,
        ("./torch-run", "dense_clutter_cases.py"),
        (cases.source.READY,),
    )
    for k in FILES:
        _, fit, trial, _ = models(k)
        yield Work(
            "clutter-capture-" + k,
            stage(k).marker(k),
            (*d.CMD[:-1], SCRIPT, k),
            (cases.READY, trial.marker(k, fit.JOINT, t.BOUND), d.CALIB.INPUTS),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        k = sys.argv[1]
        stage(k).capture(k)
        check(k)
        print("Repeated matched features and scores", k, len(REPLAY), flush=True)
