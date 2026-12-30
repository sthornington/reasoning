"""Evaluate each compact adapter and reopen the starting file after the edits."""

import sys
from pathlib import Path

import dense_contrast_fit as b
import dense_shared as shared
from binding_portable import checksum
from width_study import read

u, f, c = b.d.u, b.f, b.c
v, p = u.v, u.p


class Trial:
    def __init__(self, shared_fit):
        self.shared = shared_fit
        self.study = shared if shared_fit else b
        self.name = "shared" if shared_fit else "contrast"
        self.ROOT = (shared.ROOT if shared_fit else b.d.ROOT) / "deploy"
        self.ORDER = (*self.study.ARMS, f.LIVE)

    def fit_marker(self, k):
        return shared.DONE if self.shared else b.marker(k)

    def key(self, k, arm):
        if k not in f.LAYOUTS or arm not in self.ORDER:
            raise ValueError("Unregistered deployment")
        return k + "/" + arm

    def marker(self, k, arm, mode):
        if mode not in u.MODES:
            raise ValueError("Unknown task")
        return self.ROOT / (self.key(k, arm).replace("/", "-") + "-" + mode + ".json")

    def config(self, name, mode, inputs=None):
        k, arm = name.split("/")
        self.marker(k, arm, mode)
        cfg = u.config(u.key(k, f.LIVE), mode, inputs)
        data = shared.records() if self.shared else b.records(k)
        if arm != f.LIVE:
            cfg["adapter"] = (
                data["files"][k][arm] if self.shared else data["files"][arm]["sha256"]
            )
        return {
            **cfg,
            "driver": checksum(Path(__file__)),
            "role": self.name + "-" + k + "-" + arm,
            "fit": read(self.fit_marker(k))["digest"],
        }

    def checked(self, name, mode, file=None, inputs=None):
        k, arm = name.split("/")
        doc = read(file or self.marker(k, arm, mode))
        cfg = self.config(name, mode, inputs)
        if arm == f.LIVE:
            old = read(u.marker(k, arm, mode))
            style = "direct" if mode == v.TOOLS else "reserve"
            u.checked(u.key(k, arm), mode, inputs=inputs)
            if v.t.replay(doc, style) != v.t.replay(old, style):
                raise ValueError("Starting actions changed on reopening")
        if mode == v.TOOLS:
            return v.t.groups(doc, cfg)
        prev = read(self.marker(k, arm, v.TOOLS))
        v.t.groups(prev, self.config(name, v.TOOLS))
        if any(
            cfg[j] != prev["config"][j] for j in ("model", "adapter", "fit", "driver")
        ):
            raise ValueError("Different deployment between tasks")
        panel = (inputs or v.h.dataset())[0]
        qs, games, _ = panel
        v.h.live.verify_panel_inputs(cfg, panel)
        _, pairs, groups = v.h.live.check_panel(doc, cfg, qs, games)
        if len(groups) != 7 or any(len(g) != 16 for g in groups.values()):
            raise ValueError("Missing question pairs")
        out = {label: {j for j in ids if pairs[j]} for label, ids in groups.items()}
        out["unaided"] = set.union(*(out[j] for j in v.h.UNAIDED))
        out["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
        return out

    def run(self, k, arm, mode):
        dest = self.marker(k, arm, mode)
        name = self.key(k, arm)
        if dest.exists():
            return self.checked(name, mode)
        self.ROOT.mkdir(exist_ok=True, parents=True)
        inputs = v.h.dataset() if mode == v.THINK else None
        cfg = self.config(name, mode, inputs)
        model = p.paths(k)[0]
        adapter = f.path(k, arm) if arm == f.LIVE else self.study.adapter(k, arm)

        def verify():
            if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
                raise ValueError("Deployment changed")

        verify()
        if mode == v.TOOLS:
            return v.t.evaluate(
                name, mode, model, dest, adapter, self.config, self.checked
            )
        tmp = dest.with_suffix(".pending.json")
        v.h.live.run_plan(
            tmp,
            cfg,
            model_path=model,
            executable=v.t.search.c.m.runtime.SERVER,
            adapter=adapter,
            panel_inputs=inputs[0],
        )
        verify()
        scores = self.checked(name, mode, tmp, inputs)
        tmp.replace(dest)
        print(
            "Verified reasoning",
            name,
            {j: len(ids) for j, ids in scores.items()},
            flush=True,
        )

    def jobs(self, mode):
        from campaign import Work

        for k in f.LAYOUTS:
            if mode == v.TOOLS and not self.shared:
                yield b.job(k)
            prev = (
                self.fit_marker(k)
                if mode == v.TOOLS
                else self.marker(k, f.LIVE, v.TOOLS)
            )
            for arm in self.ORDER:
                dest = self.marker(k, arm, mode)
                yield Work(
                    self.name + "-" + mode + "-" + k + "-" + arm,
                    dest,
                    (
                        *c.d.job().command[:-2],
                        "dense_contrast_trial.py",
                        self.name,
                        k,
                        arm,
                        mode,
                    ),
                    (prev, u.marker(k, f.LIVE, mode), v.marker(p.BASE, mode)),
                )
                prev = dest


contrast = Trial(False)
transfer = Trial(True)
ORDER = contrast.ORDER
key, marker, checked, jobs = (
    contrast.key,
    contrast.marker,
    contrast.checked,
    contrast.jobs,
)

if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {study.name: study for study in (contrast, transfer)}[sys.argv[1]].run(
            *sys.argv[2:]
        )
