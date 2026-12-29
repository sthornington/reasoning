"""Compare the same student and instructions with different room to finish an action."""

import sys
import time
from functools import partial

import answer_reserve as reserve
import rule_transfer_work as w
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

e = w.trial.live.c.g.e
ROOT = w.ROOT / "boundary"
ARMS = ("intact", "during")
POLICIES = ("immediate", "reserve")
MODE = w.work.MODE


def marker(arm, policy):
    if arm not in ARMS or policy not in POLICIES:
        raise ValueError("Unregistered action policy")
    return ROOT / f"{arm}-{policy}.json"


def parent(arm):
    return w.work.marker("repeat") if arm == "intact" else w.marker(arm)


def job(arm, policy):
    from campaign import Work

    depends = [parent(arm), w.marker("during")]
    if policy == "reserve":
        depends.append(marker(arm, "immediate"))
    return Work(
        f"rule-transfer-stop-{arm}-{policy}",
        marker(arm, policy),
        (*w.job("during").command[:-2], "rule_transfer_stop.py", arm, policy),
        tuple(dict.fromkeys(depends)),
    )


def jobs():
    for policy in POLICIES:
        for arm in ARMS:
            yield job(arm, policy)


def reference(arm):
    return (
        w.work.checked("repeat", w.original())[0]
        if arm == "intact"
        else w.checked(arm)[0]
    )


def config(arm, policy):
    marker(arm, policy)
    reference(arm)
    old = read(parent(arm))
    schedule = [reserve.CAP, reserve.END, reserve.LIMIT]
    if (
        old["config"]["mode"] != MODE
        or old["config"]["budget"] != reserve.BUDGET
        or schedule != [741, [35, 6566, 1058], 24]
    ):
        raise ValueError("Changed action budget")
    return {
        **old["config"],
        "role": f"schedule-{arm}-{policy}",
        "adapter": old["config"].get("adapter"),
        "schedule": schedule,
        "policy": policy,
        "guidance": digest(e.guidance()),
        "baseline": digest(old),
    }


class Scheduled(e.pr.Portable):
    def __init__(self, client, slots, mode, policy):
        if mode != MODE or policy not in POLICIES:
            raise ValueError("Wrong work instruction")
        super().__init__(client, slots, mode)
        self.direct = e.pr.Portable(client, slots, "direct")
        self.policy = policy

    def generate(self, inputs, budget):
        if budget != reserve.BUDGET or not inputs:
            raise ValueError("Wrong tool allowance")
        replies = []
        for i in range(0, len(inputs), self.slots):
            prompts = [self.ids[q] for q in inputs[i : i + self.slots]]
            if any(p[-1:] != [34] or len(p) + budget >= e.pr.CONTEXT for p in prompts):
                raise ValueError("Invalid work prompt")
            start = time.monotonic()
            if self.policy == "reserve":
                generated = reserve.generate(self, self.direct, prompts)
                # Student.generate accounts for the stop token on completed replies.
                batch = [(r.text, r.tokens - int(r.done), r.done) for r in generated]
            else:
                raw = self.direct.complete(
                    [p + reserve.END for p in prompts], reserve.LIMIT
                )
                batch = [self.direct.decode(r, reserve.LIMIT) for r in raw]
            if len(batch) != len(prompts):
                raise ValueError("Missing tool replies")
            used = sum(n + int(done) for _, n, done in batch)
            self.calls.append([len(batch), used, time.monotonic() - start])
            replies.extend(batch)
        return replies


class Student(e.Student):
    def __init__(self, client, mode, slots, *, policy):
        super().__init__(client, mode, slots)
        self.engine = Scheduled(client, slots, mode, policy)


def checked(arm, policy, path=None):
    cfg = config(arm, policy)
    doc = read(path or marker(arm, policy))
    data = doc["data"]
    if cfg != doc["config"] or digest(data) != doc["digest"]:
        raise ValueError("Changed schedule record")
    result = w.score(data, cfg)
    limit = reserve.LIMIT if policy == "immediate" else reserve.BUDGET
    for k in ("first", "second"):
        for rec in data[k]["rows"]:
            if any(not 1 <= a[2] <= limit for a in rec["actions"]):
                raise ValueError("Action outside schedule")
    return result, data


def run(arm, policy):
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(arm, policy)
    model, adapter = w.files(w.RESET if arm == "intact" else arm)
    out = marker(arm, policy)
    pending = out.with_suffix(".pending.json")
    if checksum(model) != cfg["model"]:
        raise ValueError("Wrong base")
    data = w.trial.live.collect(
        cfg["role"],
        "direct",
        model,
        cfg,
        adapter,
        out.with_suffix(".log"),
        mode=MODE,
        student_factory=partial(Student, policy=policy),
    )
    if checksum(model) != cfg["model"] or cfg != config(arm, policy):
        raise ValueError("Changed deployment")
    write(pending, {"config": cfg, "data": data, "digest": digest(data)})
    checked(arm, policy, pending)
    pending.replace(out)
    print("Verified action schedule", arm, policy, flush=True)


def report():
    import rule_transfer_pairs as pairs
    from rule_joint_report import categories

    if not any(j.marker.exists() for j in jobs()):
        return []
    panels = pairs.errors.panels("direct")
    goal = categories("direct", w.work.target(MODE))
    _, teacher = pairs.audit(pairs.teacher(MODE), panels, 768, goal)
    lines = []
    for arm in ARMS:
        full = categories("direct", reference(arm))
        data = read(parent(arm))["data"]
        _, base = pairs.audit(data, panels, 768, full)
        for policy in ("original", *POLICIES):
            if policy == "original":
                scores = full
            elif marker(arm, policy).exists():
                outcome, data = checked(arm, policy)
                scores = categories("direct", outcome)
            else:
                continue
            cap = 24 if policy == "immediate" else 768
            totals, won = pairs.audit(data, panels, cap, scores)
            elapsed = sum(data[k]["seconds"] for k in ("first", "second"))
            for key in pairs.FIELDS:
                new, old, ref = won[key], base[key], teacher[key]
                lines.append(
                    row(
                        arm,
                        policy,
                        key,
                        totals[key]["minimal"],
                        totals[key]["cutoff"],
                        len(new),
                        len(new - old),
                        len(old - new),
                        len(new & ref),
                        len(ref - new),
                        f"{elapsed:.2f}",
                        f"{sum(data['buffers'].values()):,.2f}",
                    )
                )
    return [
        "### Can the student finish more tool decisions with a reserved action?",
        "",
        "All runs use the [deliberation instruction](ACTIVATIONS.md#can-reserving-time-for-a-tool-action-recover-the-missing-decisions). Original allows up to 768 tokens. Immediate closes the work field before generation and allows 24 tokens to act. Reserve leaves 24 tokens for an action if the model has yet to close the field after 741 tokens. All generated tokens and any inserted closing tokens fit within 768.",
        "",
        "Solved and Cutoff count individual decisions. Pairs require both directions. Gained and Lost compare pairs to the same file under Original. Kept and Missed compare with the deliberating teacher. Seconds and server buffers cover both tasks together and repeat on the two rows.",
        "",
        "| File | Rule | Task | Solved | Cutoff | Pairs | Gained | Lost | Kept | Missed | Seconds | MiB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    run(*sys.argv[1:])
