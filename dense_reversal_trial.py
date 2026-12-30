"""Score the last-layer changes from a single physical file across panels."""

import sys
from pathlib import Path

import dense_contrast_trial as base
import dense_reversal_scale as fit
import dense_scale_trial as prior
from binding_portable import checksum
from width_study import read

e, v = prior.e, prior.v
RESTORE = "reload-own"


class VerdictTrial(base.Trial):
    def __init__(self):
        self.name = "verdict-scales"
        self.ROOT = fit.ROOT / "deploy"
        self.ORDER = (*fit.ARMS, RESTORE)
        if base.f.LIVE in self.ORDER:
            raise ValueError("Ambiguous control")

    def fit_marker(self, k):
        return fit.marker(k)

    def config(self, name, mode, inputs=None):
        k, arm = name.split("/")
        self.marker(k, arm, mode)
        cfg = prior.config(prior.key(k, e.OWN), mode, inputs)
        if cfg["adapter"] is not None:
            raise ValueError("Unexpected adapter")
        if arm != RESTORE:
            cfg["model"] = fit.records(k)["files"][arm]["sha256"]
        return {
            **cfg,
            "role": self.name + "-" + k + "-" + arm,
            "driver": checksum(Path(__file__)),
            "fit": read(fit.marker(k))["digest"],
            "source_run": checksum(prior.marker(k, e.OWN, mode)),
        }

    def checked(self, name, mode, file=None, inputs=None):
        k, arm = name.split("/")
        hits = super().checked(name, mode, file, inputs)
        if arm == RESTORE:
            ref = prior.marker(k, e.OWN, mode)
            old = prior.checked(prior.key(k, e.OWN), mode, inputs=inputs)
            doc = read(file or self.marker(k, arm, mode))
            style = "direct" if mode == v.TOOLS else "reserve"
            if old != hits or v.t.replay(read(ref), style) != v.t.replay(doc, style):
                raise ValueError("Failed exact replay")
        return hits

    def run(self, k, arm, mode):
        dest = self.marker(k, arm, mode)
        name = self.key(k, arm)
        if dest.exists():
            return self.checked(name, mode)
        self.ROOT.mkdir(exist_ok=True, parents=True)
        model = e.path(k, e.OWN) if arm == RESTORE else fit.path(k, arm)
        if mode == v.TOOLS:
            return v.t.evaluate(
                name, mode, model, dest, None, self.config, self.checked
            )
        inputs = v.h.dataset()
        cfg = self.config(name, mode, inputs)
        if checksum(model) != cfg["model"]:
            raise ValueError("Unexpected model")
        tmp = dest.with_suffix(".pending.json")
        v.h.live.run_plan(
            tmp,
            cfg,
            model_path=model,
            executable=v.t.search.c.m.runtime.SERVER,
            panel_inputs=inputs[0],
        )
        if checksum(model) != cfg["model"] or cfg != self.config(name, mode, inputs):
            raise ValueError("Changed file or settings")
        scores = self.checked(name, mode, tmp, inputs)
        tmp.replace(dest)
        print(
            "Verified", name, mode, {k: len(x) for k, x in scores.items()}, flush=True
        )

    def jobs(self, mode):
        from campaign import Work

        for arm_idx, arm in enumerate(self.ORDER):
            for k in fit.f.CUTS:
                req = [fit.marker(k), prior.marker(k, e.OWN, mode)]
                if arm_idx:
                    req.append(self.marker(k, self.ORDER[arm_idx - 1], mode))
                if mode == v.THINK:
                    req.append(self.marker(k, RESTORE, v.TOOLS))
                yield Work(
                    self.name + "-" + mode + "-" + k + "-" + arm,
                    self.marker(k, arm, mode),
                    (
                        *prior.i.c.d.job().command[:-2],
                        "dense_reversal_trial.py",
                        k,
                        arm,
                        mode,
                    ),
                    tuple(req),
                )


study = VerdictTrial()


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study.run(*sys.argv[1:])
