"""Deploy two changed gate rows and verify restoration of the paired product."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_rotation_fit as fit
from binding_portable import checksum
from width_study import read

data = fit.data
original = data.probe.run
t = original.t
SCRIPT = "dense_rotation_trial.py"
UNSEEN, PRIOR, DEPTH = PANELS = ("unseen", "prior", "depth")


@cache
def controller():
    module = fit.cap.parent.isolated(original.old.source)
    module.fit, module.SCRIPT = fit, SCRIPT
    return module


@cache
def stage(k):
    study = controller().stage(k)
    source = original.stage(k)

    def layout(k, arm, panel):
        study.marker(k, arm, panel)
        cfg, paths = source.layout(k, fit.donor.PRODUCT, panel)
        record = fit.checked(k)
        if arm != fit.RESET:
            rec = record["edits"][arm]
            if any(cfg[key] != rec[key] for key in ("parameters", "bytes", "adapter")):
                raise ValueError("Different adapter or file size")
            cfg.update(model=rec["model"])
            paths = fit.model(k, arm), fit.path(k, arm)
        if sum(p.stat().st_size for p in paths) != cfg["bytes"]:
            raise ValueError("Deployment changed")
        cfg.update(
            rotation=checksum(Path(__file__)),
            correction=read(fit.marker(k))["digest"],
            file=f"rotation-{k}-{arm}",
            rule=arm,
        )
        return cfg, paths

    def checked(k, arm, panel, path=None):
        cfg, _ = layout(k, arm, panel)
        outputs = study.action.c.load(path or study.marker(k, arm, panel), cfg)
        ref = (
            source.checked(k, fit.donor.PRODUCT, panel)[1] if arm == fit.RESET else None
        )
        return cfg, outputs, t.validate(cfg, outputs, ref)

    study.layout, study.checked = layout, checked
    test = study.stages()[0]
    test.layout, test.checked = layout, checked
    return study


@cache
def panel(name):
    if name not in PANELS:
        raise ValueError("Wrong panel")
    test = fit.cap.parent.isolated(original.check.source)
    test.cases = {
        UNSEEN: data.panel(data.TEST),
        PRIOR: data.probe,
        DEPTH: original.stations.cases,
    }[name]
    test.SCRIPT = SCRIPT
    test.ORIGINAL, test.f = fit.BASE, fit
    test.base = SimpleNamespace(
        layout=lambda k, p: original.stage(k).layout(k, fit.donor.PRODUCT, p),
        marker=lambda k, p: original.stage(k).marker(k, fit.donor.PRODUCT, p),
    )
    test.RULES = (fit.BASE, *fit.ARMS)
    test.ARMS = {f"{k}-{a}": (k, a) for a in test.RULES for k in fit.FILES}
    test.runner = stage

    def locate(key):
        if name != UNSEEN:
            source = data.probe.stage() if name == PRIOR else original.paired(True)
            if key == test.TEACHER:
                return source.marker(key)
            k, arm = test.ARMS[key]
            if arm == fit.BASE:
                return source.marker(k + "-" + fit.donor.PRODUCT)
        return test.cases.ROOT / ("rotation-" + key + ".json")

    test.marker = locate
    if name != UNSEEN:
        evaluate = test.experiment()
        previous = evaluate.checked

        def checked(key, path=None):
            if key == test.TEACHER or test.ARMS[key][1] == fit.BASE:
                ref = data.probe.stage() if name == PRIOR else original.paired(True)
                old = (
                    key
                    if key == test.TEACHER
                    else test.ARMS[key][0] + "-" + fit.donor.PRODUCT
                )
                return ref.experiment().checked(old, path)
            if test.ARMS[key][1] == fit.RESET:
                k = test.ARMS[key][0]
                cfg, _ = evaluate.setup(key)
                outputs = evaluate.c.load(path or evaluate.marker(key), cfg)
                original_data = checked(k + "-" + fit.BASE)[1]
                reference = original_data["trials"][t.FIRST]["rows"]
                return cfg, outputs, evaluate.validate(cfg, outputs, reference)
            return previous(key, path)

        evaluate.checked = checked
    return test


def jobs(which):
    from campaign import Work

    for w in controller().jobs(which):
        needs = w.requires
        if w.command[-2] == fit.RESET:
            k = w.command[-3]
            needs = (*needs, original.stage(k).marker(k, fit.donor.PRODUCT, which))
        yield Work(
            w.key.replace("clutter-", "rotation-", 1), w.marker, w.command, needs
        )


def paired(name):
    from campaign import Work

    test = panel(name)
    for w in test.jobs():
        if w.marker == test.cases.READY:
            continue
        key = w.command[-1]
        if name != UNSEEN and (key == test.TEACHER or test.ARMS[key][1] == fit.BASE):
            continue
        needs = w.requires
        if key != test.TEACHER and test.ARMS[key][1] == fit.BASE:
            needs = (*needs, fit.marker(test.ARMS[key][0]))
        yield Work(
            f"rotation-{name}-{key}", w.marker, (*w.command[:-1], name, key), needs
        )


def sequence():
    yield from fit.jobs()
    yield from jobs(t.BOUND)
    yield from paired(UNSEEN)
    yield from paired(PRIOR)
    yield from paired(DEPTH)
    yield from jobs(t.TRANSFER)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] in PANELS:
            panel(sys.argv[1]).experiment().run(sys.argv[2])
        else:
            stage(sys.argv[1]).run(*sys.argv[1:])
