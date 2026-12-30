"""Run the adapter-free reasoning panel against verified cue and verdict files.

Tool plans record an absent adapter as null. The reasoning engine requires
that key to be absent. Retain the original tool drivers and their checksums.
"""

import sys
from dataclasses import replace
from pathlib import Path

import dense_cue_trial as cue
import dense_reversal_trial as verdict
import dense_scale_trial as prior
from binding_portable import checksum
from width_study import read

v, h = prior.v, prior.h


def reason_plan(parent, tools, tool_file):
    if "adapter" in parent or "adapter" not in tools or tools["adapter"] is not None:
        raise ValueError("Expected a standalone model on both panels")
    return {
        **parent,
        **{key: tools[key] for key in ("model", "role", "fit", "driver")},
        "reason_driver": checksum(Path(__file__)),
        "tool_run": checksum(tool_file),
    }


class StaticReason:
    def config(self, name, mode, inputs=None):
        if mode == v.TOOLS:
            return super().config(name, mode, inputs)
        k, arm = name.split("/")
        self.marker(k, arm, mode)
        parent = prior.config(prior.key(k, prior.e.OWN), mode, inputs)
        tools = super().config(name, v.TOOLS)
        cfg = reason_plan(parent, tools, self.marker(k, arm, v.TOOLS))
        cfg["references"] = [
            checksum(prior.marker(layout, variant, mode))
            for layout, variant in self.references(k)
        ]
        return cfg

    def checked(self, name, mode, file=None, inputs=None):
        if mode == v.TOOLS:
            return super().checked(name, mode, file, inputs)
        k, arm = name.split("/")
        inputs = inputs or h.dataset()
        super().checked(name, v.TOOLS)
        plan = self.config(name, mode, inputs)
        doc = read(file or self.marker(k, arm, mode))
        panel = inputs[0]
        h.live.verify_panel_inputs(plan, panel)
        _, wins, groups = h.live.check_panel(doc, plan, panel[0], panel[1])
        if set(groups) != set(h.repeat.DOMAINS) or any(
            len(g) != 16 for g in groups.values()
        ):
            raise ValueError("Incomplete reasoning panel")
        scores = {t: {i for i in group if wins[i]} for t, group in groups.items()}
        scores["unaided"] = set.union(*(scores[t] for t in h.UNAIDED))
        scores["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
        if arm == self.ORDER[-1]:
            origin = prior.marker(k, prior.e.OWN, mode)
            ref = prior.checked(prior.key(k, prior.e.OWN), mode, inputs=inputs)
            if ref != scores or prior.t.replay(doc, "reserve") != prior.t.replay(
                read(origin), "reserve"
            ):
                raise ValueError("Starting model failed exact replay")
        return scores

    def jobs(self, mode):
        for job in super().jobs(mode):
            if mode == v.TOOLS:
                yield job
                continue
            script = job.command.index(self.script)
            cmd = (
                *job.command[:script],
                "dense_static_reason.py",
                self.name,
                *job.command[script + 1 :],
            )
            yield replace(job, command=cmd)


class CueReason(StaticReason, cue.SortTrial):
    script = "dense_cue_trial.py"

    def references(self, k):
        return cue.cut.CONTROL


class VerdictReason(StaticReason, verdict.VerdictTrial):
    script = "dense_reversal_trial.py"

    def references(self, k):
        return [(k, prior.e.OWN)]


sorts, verdicts = CueReason(), VerdictReason()


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study = {s.name: s for s in (sorts, verdicts)}[sys.argv[1]]
        if sys.argv[-1] != v.THINK:
            raise ValueError("Only reasoning uses this runner")
        study.run(*sys.argv[2:])
