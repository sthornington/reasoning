"""Keep one reloaded input projection enabled across every domain."""

import sys
from pathlib import Path

import dense_quiet_fit as fit
import dense_sensitivity_trial as st
from binding_portable import checksum
from width_study import read

a, v = fit.a, st.v
ORDER = (*fit.q.ARMS, st.RESET)


def adapter(k, arm):
    return a.adapter(k) if arm == st.RESET else fit.path(k, arm)


class QuietTrial(st.ProjectionTrial):
    def __init__(self):
        self.name = "quiet"
        self.study = sys.modules[__name__]
        self.ROOT = fit.ROOT / "deploy"
        self.ORDER = ORDER

    def fit_marker(self, k):
        return fit.marker(k)

    def key(self, k, arm):
        if k not in a.LAYOUTS or arm not in ORDER:
            raise ValueError("Unknown projection")
        return k + "/" + arm

    def config(self, name, mode, inputs=None):
        k, arm = name.split("/")
        self.marker(k, arm, mode)
        cfg = v.config(k, mode, inputs)
        doc = fit.checked(k)
        sha = fit.config(k)["starting"] if arm == st.RESET else doc["models"][arm]
        return {
            **cfg,
            "adapter": sha,
            "fit": read(fit.marker(k))["digest"],
            "role": self.name + "-" + k + "-" + arm,
            "driver": checksum(Path(__file__)),
            "runner": checksum(Path(st.trial.__file__)),
            "parent_runner": checksum(Path(st.__file__)),
        }

    def jobs(self, mode):
        from campaign import Work

        for i, arm in enumerate(ORDER):
            for k in a.LAYOUTS:
                required = (self.fit_marker(k), st.reference(k, mode))
                if i:
                    required += (self.marker(k, ORDER[i - 1], mode),)
                if mode == v.THINK:
                    required += (self.marker(k, st.RESET, v.TOOLS),)
                yield Work(
                    self.name + "-" + mode + "-" + k + "-" + arm,
                    self.marker(k, arm, mode),
                    (*a.c.d.job().command[:-2], "dense_quiet_trial.py", k, arm, mode),
                    required,
                )


study = QuietTrial()


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study.run(*sys.argv[1:])
