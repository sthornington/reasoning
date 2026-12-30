"""Replay the matched date decisions and use the identical files on complete tasks."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_shield13_fit as f
from binding_portable import checksum
from width_study import read

p, e, a, c, m = f.p, f.e, f.a, f.c, f.m
t, u, st, v = e.t, e.u, e.t.st, e.t.v
ORDER = (*m.ARMS, st.RESET)


def adapter(k, arm):
    return a.adapter(k) if arm == st.RESET else f.path(k, arm)


def marker(k):
    return f.marker(k).with_name(k + "-probe.json")


def validation(k):
    return {
        "driver": checksum(Path(__file__)),
        "export": read(f.marker(k))["digest"],
        "prior": read(e.marker(k))["digest"],
        "cases": read(p.path(k, u.REPEAT))["digest"],
    }


def checked(k, file=None):
    data = c.load(file or marker(k), validation(k))
    if set(data) != set(m.ARMS):
        raise ValueError("Missing comparison")
    for z in data.values():
        p.validate(z)
    return data


def replay(k):
    if marker(k).exists():
        return checked(k)
    cfg = validation(k)
    ref = p.checked(k, u.REPEAT)[p.EDIT]
    full = e.checked(k)[e.HIGH]["scores"]
    ids = u.checked()[u.REPEAT]
    export = f.checked(k)
    p.built()
    model = read(f.obs.marker(k))["config"]["model"]

    def verify():
        if checksum(a.p.paths(k)[0]) != model or f.checked(k) != export:
            raise ValueError("Changed files")

    verify()
    with TemporaryDirectory(dir=f.ROOT) as tmp:
        folder = Path(tmp)

        def run(name, path):
            return p.scores(p.capture(k, ids, path, folder, name))

        base, high = f.sources(k)
        if run("dual", base) != ref or run("full", high) != full:
            raise ValueError("Different reference scores")
        data = {arm: run(arm, adapter(k, arm)) for arm in m.ARMS}
        if run("again", base) != ref:
            raise ValueError("Failed to restore Dual")
    verify()
    c.save(marker(k), cfg, data, lambda z: checked(k, z))
    print("Verified deployments and reference replay", k, flush=True)


def probes():
    from campaign import Work

    for k in a.LAYOUTS:
        yield Work(
            "shield-scores-" + k,
            marker(k),
            (*c.d.job().command[:-2], "dense_shield13_trial.py", "probe", k),
            (f.marker(k),),
        )


class Selective(st.ProjectionTrial):
    def __init__(self):
        self.name = "shield"
        self.study = sys.modules[__name__]
        self.ROOT = f.ROOT / "trial"
        self.ORDER = ORDER

    def key(self, k, arm):
        if k not in a.LAYOUTS or arm not in ORDER:
            raise ValueError("Unknown arm")
        return k + "/" + arm

    def fit_marker(self, k):
        return f.marker(k)

    def config(self, name, mode, inputs=None):
        k, arm = name.split("/")
        self.marker(k, arm, mode)
        cfg = v.config(k, mode, inputs)
        result = f.checked(k)
        checked(k)
        sha = p.f.config(k)["starting"] if arm == st.RESET else result["sha"][arm]
        return {
            **cfg,
            "adapter": sha,
            "fit": read(f.marker(k))["digest"],
            "probe": read(marker(k))["digest"],
            "role": self.name + "-" + k + "-" + arm,
            "driver": checksum(Path(__file__)),
            "runner": checksum(Path(st.trial.__file__)),
            "base_runner": checksum(Path(st.__file__)),
        }

    def jobs(self, mode):
        from campaign import Work

        for i, arm in enumerate(ORDER):
            for k in a.LAYOUTS:
                require = (
                    marker(k),
                    st.reference(k, mode),
                    t.study.marker(k, p.EDIT, mode),
                )
                if i:
                    require += (self.marker(k, ORDER[i - 1], mode),)
                if mode == v.THINK:
                    require += (self.marker(k, st.RESET, v.TOOLS),)
                yield Work(
                    self.name + "-" + mode + "-" + k + "-" + arm,
                    self.marker(k, arm, mode),
                    (*c.d.job().command[:-2], "dense_shield13_trial.py", k, arm, mode),
                    require,
                )


study = Selective()
if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "probe":
            replay(sys.argv[2])
        else:
            study.run(*sys.argv[1:])
