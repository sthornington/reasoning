"""Deploy the affine edits in the same GPU runner and check every score and action."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_device_assess as m
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

f, t, n, a = m.fit, m.t, m.n, m.a
D = f.patch.D
SCRIPT = Path(__file__)
ROOT = f.ROOT / "physical"
GPU = t.GPU


def settings(device):
    if device != GPU:
        raise ValueError("This edit applies to the GPU deployment only")
    return [(D, arm) for arm in f.ARMS]


def config(device, i):
    d, arm = stage().condition(device, i)
    f.checked()
    return {
        "script": checksum(SCRIPT),
        "runner": checksum(t.SCRIPT),
        "source": a.t.checked(t.CPU)[a.z.EDGE][0],
        "native": t.native.built(),
        "calibration": read(f.DONE)["digest"],
        "head": checksum(f.head(d, arm)),
        "data": a.validate(),
        "depth": d,
        "arm": arm,
        "index": i,
        "backend": device,
    }


@cache
def stage():
    v = isolated(t)
    v.SCRIPT, v.ROOT = SCRIPT, ROOT
    v.settings, v.config, v.validate = settings, config, validate
    v.f = SimpleNamespace(c=t.f.c, head=f.head)
    return v


def marker(i):
    return stage().marker(GPU, i)


def check_prediction(prediction, actual, bounds):
    error = max(abs(x - y) for x, y in zip(prediction, actual, strict=True))
    if any(abs(x - y) > z for x, y, z in zip(prediction, actual, bounds, strict=True)):
        raise ValueError("Physical prediction exceeded rounding bound")
    matched = m.act(prediction) == m.act(actual)
    if not matched and f.certified(prediction, bounds):
        raise ValueError("Prediction contradicted a certified choice")
    return int(matched), error


@cache
def validate(device):
    old = t.validate(t.CPU)[D, t.f.BASE][0]
    data = {}
    for i, (d, arm) in enumerate(settings(device)):
        info, series, seconds, rss = stage().checked(device, i)
        if info != old:
            raise ValueError("Physical body changed")
        scores = m.packed_rows(marker(i), 1152)
        if m.play(m.first, scores) != series:
            raise ValueError("Interactive trace changed")
        predicted = m.predict(m.first, d, arm)
        if arm == f.BASE and scores != predicted:
            raise ValueError("Original GPU scores changed")
        bounds = f.entry(d, arm)[2]
        pairs = [
            check_prediction(x, y, bounds)
            for x, y in zip(predicted, scores, strict=True)
        ]
        data[arm] = (
            info,
            series,
            seconds,
            rss,
            sum(v for v, _ in pairs),
            max(err for _, err in pairs),
        )
    if stage().checked(device, len(f.ARMS))[:2] != stage().checked(device, 0)[:2]:
        raise ValueError("Failed original deployment rollback")
    return data


def jobs():
    yield from f.patch.jobs()
    yield f.job()
    parent = n.z.trial.prior.job()
    prev = m.ready(m.first, D)
    for i in range(len(f.ARMS) + 1):
        yield replace(
            parent,
            key=f"portable-device-calibration-physical-{i}",
            marker=marker(i),
            command=(*parent.command[:-2], SCRIPT.name, str(i)),
            requires=(prev, f.DONE),
        )
        prev = marker(i)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(GPU, int(sys.argv[1]))
