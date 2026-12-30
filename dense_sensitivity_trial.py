"""Use identical signed projections for complete searches, thinking and games."""

import sys
from pathlib import Path

import dense_contrast_trial as trial
import dense_sensitivity as fit
from binding_portable import checksum
from width_study import read

s, p, c, v = fit.s, fit.p, fit.c, trial.v
RESET = "restore"
ORDER = (*fit.ARMS, RESET)
LAYOUTS = (fit.WIDE, *reversed(fit.f.LAYOUTS))


def reference(k, mode):
    if k == fit.WIDE:
        return v.marker(k, mode)
    return trial.transfer.marker(k, s.SHARED, mode)


def original(k, mode, inputs=None):
    if k == fit.WIDE:
        return v.checked(k, mode, inputs=inputs)
    return trial.transfer.checked(trial.transfer.key(k, s.SHARED), mode, inputs=inputs)


def adapter(k, arm):
    if arm != RESET:
        return fit.adapter(k, arm)
    return c.TOOL if k == fit.WIDE else s.adapter(k, s.SHARED)


class ProjectionTrial(trial.Trial):
    def __init__(self):
        self.name = "sensitivity"
        self.study = sys.modules[__name__]
        self.ROOT = fit.ROOT / "deploy"
        self.ORDER = ORDER

    def fit_marker(self, k):
        if k not in LAYOUTS:
            raise ValueError("Unknown layout")
        return fit.DONE

    def key(self, k, arm):
        if k not in LAYOUTS or arm not in ORDER:
            raise ValueError("Invalid deployment")
        return k + "/" + arm

    def config(self, name, mode, inputs=None):
        k, arm = name.split("/")
        self.marker(k, arm, mode)
        cfg = v.config(k, mode, inputs)
        source = fit.records()
        if arm == RESET:
            sha = (
                c.setup()["reference"]["adapter"]
                if k == fit.WIDE
                else s.records()["files"][k][s.SHARED]
            )
        else:
            sha = source["files"][k][arm]["sha256"]
        return {
            **cfg,
            "adapter": sha,
            "fit": read(fit.DONE)["digest"],
            "role": self.name + "-" + k + "-" + arm,
            "driver": checksum(Path(__file__)),
            "runner": checksum(Path(trial.__file__)),
        }

    def checked(self, name, mode, file=None, inputs=None):
        k, arm = name.split("/")
        result = super().checked(name, mode, file, inputs)
        if arm == RESET:
            prior = original(k, mode, inputs)
            style = "direct" if mode == v.TOOLS else "reserve"
            doc = read(file or self.marker(k, arm, mode))
            if result != prior or v.t.replay(doc, style) != v.t.replay(
                read(reference(k, mode)), style
            ):
                raise ValueError("Reopening changed responses")
        return result

    def jobs(self, mode):
        from campaign import Work

        for idx, arm in enumerate(ORDER):
            for k in LAYOUTS:
                previous = self.marker(k, ORDER[idx - 1], mode) if idx else fit.DONE
                start = reference(k, mode)
                required = (previous, start)
                if mode == v.THINK:
                    required += (self.marker(k, RESET, v.TOOLS),)
                yield Work(
                    self.name + "-" + mode + "-" + k + "-" + arm,
                    self.marker(k, arm, mode),
                    (
                        *c.d.job().command[:-2],
                        "dense_sensitivity_trial.py",
                        k,
                        arm,
                        mode,
                    ),
                    required,
                )


study = ProjectionTrial()


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study.run(*sys.argv[1:])
