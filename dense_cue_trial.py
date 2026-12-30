"""Run both independent panels using the exact files measured in the cue study."""

import sys
from pathlib import Path

import dense_contrast_trial as base
import dense_cue_cut as cut
import dense_scale_trial as prior
from binding_portable import checksum
from width_study import read

v, e, m = prior.v, prior.e, cut.m
REF = m.p.CONDITIONAL
RESTORE = "restore-before-sort"


class SortTrial(base.Trial):
    def __init__(self):
        self.name = "cue"
        self.ROOT = m.ROOT / "deploy"
        self.ORDER = (*m.SORTS, RESTORE)
        if base.f.LIVE in self.ORDER:
            raise ValueError("Ambiguous deployment")

    def fit_marker(self, k):
        if k != REF:
            raise ValueError("Wrong starting layout")
        return cut.DONE

    def config(self, name, mode, inputs=None):
        k, arm = name.split("/")
        self.marker(k, arm, mode)
        cfg = prior.config(prior.key(k, e.OWN), mode, inputs)
        if cfg["adapter"] is not None:
            raise ValueError("Unexpected external adapter")
        if arm != RESTORE:
            cfg["model"] = cut.records()["files"][arm]
        return {
            **cfg,
            "role": "cue-" + arm,
            "driver": checksum(Path(__file__)),
            "fit": read(self.fit_marker(k))["digest"],
            "comparison": {
                layout: checksum(prior.marker(layout, method, mode))
                for layout, method in cut.CONTROL
            },
        }

    def checked(self, name, mode, file=None, inputs=None):
        k, arm = name.split("/")
        hits = super().checked(name, mode, file, inputs)
        if arm == RESTORE:
            expected = prior.checked(prior.key(k, e.OWN), mode, inputs=inputs)
            style = "direct" if mode == v.TOOLS else "reserve"
            doc = read(file or self.marker(k, arm, mode))
            origin = read(prior.marker(k, e.OWN, mode))
            if expected != hits or v.t.replay(origin, style) != v.t.replay(doc, style):
                raise ValueError("Changed deployment on reopening")
        return hits

    def run(self, arm, mode):
        dest = self.marker(REF, arm, mode)
        name = self.key(REF, arm)
        if dest.exists():
            return self.checked(name, mode)
        self.ROOT.mkdir(exist_ok=True, parents=True)
        model = e.path(REF, e.OWN) if arm == RESTORE else cut.path(arm)
        if mode == v.TOOLS:
            return v.t.evaluate(
                name, mode, model, dest, None, self.config, self.checked
            )
        inputs = v.h.dataset()
        cfg = self.config(name, mode, inputs)
        if checksum(model) != cfg["model"]:
            raise ValueError("Unexpected deployment")
        tmp = dest.with_suffix(".pending.json")
        v.h.live.run_plan(
            tmp,
            cfg,
            model_path=model,
            executable=v.t.search.c.m.runtime.SERVER,
            panel_inputs=inputs[0],
        )
        if checksum(model) != cfg["model"] or cfg != self.config(name, mode, inputs):
            raise ValueError("Changed model or context")
        hits = self.checked(name, mode, tmp, inputs)
        tmp.replace(dest)
        print("Verified", name, mode, {k: len(v) for k, v in hits.items()}, flush=True)

    def jobs(self, mode):
        from campaign import Work

        deps = [cut.DONE, *(prior.marker(k, a, mode) for k, a in cut.CONTROL)]
        if mode == v.THINK:
            deps.append(self.marker(REF, RESTORE, v.TOOLS))
        for i, arm in enumerate(self.ORDER):
            prev = [self.marker(REF, self.ORDER[i - 1], mode)] if i else []
            yield Work(
                "cue-sort-" + mode + "-" + arm,
                self.marker(REF, arm, mode),
                (*prior.i.c.d.job().command[:-2], "dense_cue_trial.py", arm, mode),
                tuple(deps + prev),
            )


study = SortTrial()


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study.run(*sys.argv[1:])
