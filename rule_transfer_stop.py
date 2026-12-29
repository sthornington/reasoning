"""Compare the same student and instructions with different room to finish an action."""

import sys
import time
from functools import partial
from itertools import pairwise

import answer_reserve as reserve
import rule_transfer_work as w
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

e = w.trial.live.c.g.e
ROOT = w.ROOT / "boundary"
ORIGINAL = ("intact", "during")
EXTRA = w.PROJECTION[:2]
ARMS = (*ORIGINAL, *EXTRA)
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
    if arm == EXTRA[1]:
        depends.append(marker(EXTRA[0], policy))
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


def stability(routes):
    from rule_transfer_pairs import interaction

    modes = ("direct", "immediate", "original")
    if not all((name, mode) in routes for name in EXTRA for mode in modes):
        return []
    family = {}
    keys = routes[EXTRA[0], modes[0]]
    for key in keys:
        family.setdefault((key[0], key[1][0]), set()).add(key)
    solved = {}
    retained = []
    for name in EXTRA:
        for mode in modes:
            seen = routes[name, mode]
            if {k: x[0] for k, x in seen.items()} != {k: x[0] for k, x in keys.items()}:
                raise ValueError("Mismatched response conditions")
            solved[name, mode] = {k for k, v in seen.items() if v[1] == "solved"}
        first, other, free = [solved[name, mode] for mode in modes]
        retained.append(
            row(
                name,
                len(keys),
                len(first),
                len(other),
                len(free),
                len(first | other | free),
                len(first & other & free),
            )
        )
    results = []
    for a, b in pairwise(modes):
        left, right, delta = interaction(
            list(family.values()),
            *[tuple(solved[name, m] for name in EXTRA) for m in (a, b)],
        )
        results.append(row(a, b, left[0], right[0], *delta[:4], f"{delta[4]:.6g}"))
    return [
        "### How many searches survived all three response settings?",
        "",
        "Both files face the same searches. Direct and Immediate allow 24 tokens to act, with different instructions. Immediate and Original share the deliberation instructions, but only Original allows up to 768 tokens of work and action. Any and All count the union and intersection of successes on the same cases.",
        "",
        "| File | Cases | Direct | Immediate | Original | Any | All |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *retained,
        "",
        "Effect means additional searches completed after the layer 22 edit. Change subtracts the earlier effect from the later one. The final columns give changes by topic and an exploratory two-sided sign flip over whole topics, keeping each case and its settings together. Repeated use of the same catalogs limits generalization.",
        "",
        "| From | To | Earlier effect | Later effect | Change | Larger | Smaller | Tied | Grouped p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
    ]


def by_schedule(teacher, original, immediate, reserved):
    """Disjoint teacher successes, preserving the identities of the two decisions."""
    groups = (
        original & immediate,
        original - immediate,
        immediate - original,
        teacher - (original | immediate),
    )
    totals = [
        len(cases)
        for group in groups
        for cases in (teacher & group & reserved, (teacher & group) - reserved)
    ]
    if sum(totals) != len(teacher):
        raise ValueError("Lost teacher successes across schedules")
    return totals


def report():
    import rule_transfer_pairs as pairs
    from rule_joint_report import categories

    if not any(j.marker.exists() for j in jobs()):
        return []
    panels = pairs.errors.panels("direct")
    goal = categories("direct", w.work.target(MODE))
    _, teacher = pairs.audit(pairs.teacher(MODE), panels, 768, goal)
    lines = []
    matched = []
    goal_routes = pairs.routes(pairs.teacher(MODE), panels, 768, goal)
    routes = {}
    coverage = []
    for arm in ARMS:
        if not parent(arm).exists():
            continue
        full = categories("direct", reference(arm))
        data = read(parent(arm))["data"]
        _, base = pairs.audit(data, panels, 768, full)
        immediate = None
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
            if policy == "immediate":
                immediate = won
            if policy == "reserve":
                if immediate is None:
                    raise ValueError("Missing immediate comparison")
                for key in pairs.FIELDS:
                    coverage.append(
                        row(
                            arm,
                            key,
                            len(teacher[key]),
                            *by_schedule(
                                teacher[key], base[key], immediate[key], won[key]
                            ),
                        )
                    )
            if arm in EXTRA:
                routes[arm, policy] = pairs.routes(data, panels, cap, scores)
                if policy == "original":
                    routes[arm, "direct"] = pairs.routes(
                        read(w.source(arm))["data"],
                        panels,
                        24,
                        categories("direct", w.direct(arm)),
                    )
                else:
                    refs = [(arm, "original")]
                    if policy == "immediate":
                        refs.append((arm, "direct"))
                    if arm == EXTRA[1]:
                        refs.append((EXTRA[0], policy))
                    for ref in refs:
                        for tool in ("facts", "web"):
                            (
                                n,
                                a,
                                z,
                                added,
                                _,
                                lost,
                                *failures,
                                teacher_count,
                                kept,
                                missed,
                            ) = pairs.changes(
                                routes[ref], routes[arm, policy], goal_routes, tool
                            )
                            matched.append(
                                row(
                                    *ref,
                                    arm,
                                    policy,
                                    tool,
                                    n,
                                    a,
                                    z,
                                    added,
                                    lost,
                                    sum(failures[:-1]),
                                    failures[-1],
                                    teacher_count,
                                    kept,
                                    missed,
                                )
                            )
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
        *(
            [
                "The following eight columns partition the pairs the 120B teacher solved. O, I and R mean Original, Immediate and Reserve. For example, R only counts teacher pairs recovered exclusively by reserving time. The union across schedules is a retrospective diagnostic. A deployed student has to choose how to spend its time before it knows the answer.",
                "",
                "| File | Task | Teacher | All three | O + I only | O + R only | O only | I + R only | I only | R only | None |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *coverage,
                "",
            ]
            if coverage
            else []
        ),
        *(
            [
                "### Does closing the work field restore the correct source?",
                "",
                "The [matched comparisons](ACTIVATIONS.md#did-the-extra-work-change-which-source-the-student-chose) compare complete searches by first required tool. Direct and Immediate both close the work field and use 24 tokens. Only Direct omits the deliberation guidance. First and Later partition losses by whether the new system failed at the opening call or after a correct opening. The teacher used the full deliberation allowance.",
                "",
                "| From | Policy | To | Policy | Tool | Cases | Prior | Now | Gained | Lost | First | Later | Teacher | Kept | Missed |",
                "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *matched,
                "",
            ]
            if matched
            else []
        ),
        *stability(routes),
    ]


if __name__ == "__main__":
    run(*sys.argv[1:])
