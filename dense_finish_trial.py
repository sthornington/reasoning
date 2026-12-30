"""Evaluate single-factor exchanges on autonomous searches and reasoning."""

import sys
from pathlib import Path

import dense_finish_edit as edit
from binding_portable import checksum
from width_study import read

p, t, u, a, c = edit.p, edit.t, edit.u, edit.a, edit.c
st, v = t.st, t.v
ORDER = (*edit.ARMS, st.RESET)
adapter = edit.adapter


class FinishTrial(st.ProjectionTrial):
    def __init__(self):
        self.name = "finish"
        self.study = sys.modules[__name__]
        self.ROOT = edit.ROOT / "trials"
        self.ORDER = ORDER

    def key(self, k, arm):
        if k not in a.LAYOUTS or arm not in ORDER:
            raise ValueError("Unregistered intervention")
        return k + "/" + arm

    def fit_marker(self, k):
        return edit.marker(k)

    def config(self, name, mode, inputs=None):
        k, arm = name.split("/")
        self.marker(k, arm, mode)
        cfg = v.config(k, mode, inputs)
        doc = edit.checked(k)
        sha = edit.f.config(k)["starting"] if arm == st.RESET else doc[arm]["sha256"]
        return {
            **cfg,
            "adapter": sha,
            "fit": read(edit.marker(k))["digest"],
            "role": self.name + "-" + k + "-" + arm,
            "driver": checksum(Path(__file__)),
            "runner": checksum(Path(st.trial.__file__)),
            "parent_runner": checksum(Path(st.__file__)),
        }

    def jobs(self, mode):
        from campaign import Work

        for i, arm in enumerate(ORDER):
            for k in a.LAYOUTS:
                required = (
                    edit.marker(k),
                    st.reference(k, mode),
                    t.study.marker(k, p.EDIT, mode),
                )
                if i:
                    required += (self.marker(k, ORDER[i - 1], mode),)
                if mode == v.THINK:
                    required += (self.marker(k, st.RESET, v.TOOLS),)
                yield Work(
                    self.name + "-" + mode + "-" + k + "-" + arm,
                    self.marker(k, arm, mode),
                    (*c.d.job().command[:-2], "dense_finish_trial.py", k, arm, mode),
                    required,
                )


study = FinishTrial()

if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study.run(*sys.argv[1:])
