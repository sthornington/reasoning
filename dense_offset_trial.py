"""Measure the selected and control files with separate launches and exact replays."""

import sys
from pathlib import Path

import dense_contrast_trial as base
import dense_offset_cut as cut
import dense_static_reason as static
from binding_portable import checksum
from width_study import read

prior, v, h = static.prior, static.v, static.h
e = prior.e
MOVED, OWN = "reopen-moved", "reopen-own"
REPLAY = {MOVED: e.MOVED, OWN: e.OWN}


class Tools(base.Trial):
    def __init__(self):
        self.name = "offset"
        self.ROOT = cut.ROOT / "deploy"
        self.ORDER = (*cut.ARMS, MOVED, OWN)

    def references(self, k):
        return [(k, e.OWN), (k, e.MOVED)]

    def config(self, name, mode, inputs=None):
        k, arm = name.split("/")
        self.marker(k, arm, mode)
        if mode != v.TOOLS:
            raise ValueError("Wrong tool panel")
        ref = prior.key(k, REPLAY.get(arm, e.OWN))
        cfg = prior.config(ref, mode)
        if cfg["adapter"] is not None:
            raise ValueError("Unexpected external adapter")
        if arm in cut.ARMS:
            cfg["model"] = cut.records(k)["files"][arm]["sha256"]
        return {
            **cfg,
            "role": self.name + "-" + k + "-" + arm,
            "driver": checksum(Path(__file__)),
            "fit": read(cut.marker(k))["digest"],
            "sources": [
                checksum(prior.marker(j, a, mode)) for j, a in self.references(k)
            ],
        }

    def replay(self, k, arm, mode, file, inputs, scores):
        first = prior.marker(k, REPLAY[arm], mode)
        before = prior.checked(prior.key(k, REPLAY[arm]), mode, inputs=inputs)
        style = "direct" if mode == v.TOOLS else "reserve"
        replay = prior.t.replay
        if before != scores or replay(read(file), style) != replay(read(first), style):
            raise ValueError("Source file failed exact replay")

    def checked(self, name, mode, file=None, inputs=None):
        k, arm = name.split("/")
        file = file or self.marker(k, arm, mode)
        scores = prior.t.groups(read(file), self.config(name, mode))
        if arm in REPLAY:
            self.replay(k, arm, mode, file, inputs, scores)
        return scores


class Trial(static.StaticReason, Tools):
    def checked(self, name, mode, file=None, inputs=None):
        scores = super().checked(name, mode, file, inputs)
        k, arm = name.split("/")
        # StaticReason already checks the final reopening against Own.
        if mode == v.THINK and arm == MOVED:
            file = file or self.marker(k, arm, mode)
            self.replay(k, arm, mode, file, inputs, scores)
        return scores

    def run(self, k, arm, mode):
        dest = self.marker(k, arm, mode)
        name = self.key(k, arm)
        if dest.exists():
            return self.checked(name, mode)
        model = e.path(k, REPLAY[arm]) if arm in REPLAY else cut.path(k, arm)
        if mode == v.TOOLS:
            return prior.t.evaluate(
                name, mode, model, dest, None, self.config, self.checked
            )
        panel = h.dataset()
        cfg = self.config(name, mode, panel)
        if checksum(model) != cfg["model"]:
            raise ValueError("Unexpected model")
        tmp = dest.with_suffix(".pending.json")
        h.live.run_plan(
            tmp,
            cfg,
            model_path=model,
            executable=prior.t.search.c.m.runtime.SERVER,
            panel_inputs=panel[0],
        )
        if checksum(model) != cfg["model"]:
            raise ValueError("File changed during the panel")
        scores = self.checked(name, mode, tmp, panel)
        tmp.replace(dest)
        print("Verified", name, {key: len(x) for key, x in scores.items()}, flush=True)

    def jobs(self, mode):
        from campaign import Work

        for i, arm in enumerate(self.ORDER):
            for k in cut.f.CUTS:
                deps = [
                    cut.marker(k),
                    *(prior.marker(j, a, mode) for j, a in self.references(k)),
                ]
                if mode == v.THINK:
                    deps.append(self.marker(k, OWN, v.TOOLS))
                if i:
                    deps.append(self.marker(k, self.ORDER[i - 1], mode))
                yield Work(
                    f"{self.name}-{mode}-{k}-{arm}",
                    self.marker(k, arm, mode),
                    (
                        *prior.i.c.d.job().command[:-2],
                        "dense_offset_trial.py",
                        k,
                        arm,
                        mode,
                    ),
                    tuple(deps),
                )


study = Trial()

if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study.run(*sys.argv[1:])
