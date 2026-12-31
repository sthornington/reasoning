"""Independent teacher and two student budgets after freezing both intervention families."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_entry_groups as resample
import dense_scale_entry_next as next_step
import dense_scale_entry_trial as trial
import dense_scale_offset_fit as gate
import dense_scale_transfer_report as scoring
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from width_study import read

t, j, c, d = trial.t, trial.j, trial.c, trial.d
SCRIPT = Path(__file__)
ROOT = d.ROOT / "confirm"
SEAL = ROOT / "seed.json"
POST, CONTEXT = "small-post", "small-context"
ARMS = (t.REF, c.BASE, *d.ARMS, POST, CONTEXT, c.RESET)
TITLE = "**Do the work and gate edits repeat on a fresh 384 questions?**"


def deployment(m):
    if m in (t.REF, c.BASE, c.RESET):
        return t.deployment(m)
    if m in d.ARMS:
        return d.deployment(m)
    if m in (POST, CONTEXT):
        return gate.deployment(m)
    raise ValueError("Unknown repeat treatment")


def generate(seed):
    original = t.generate(seed)[t.s.TEST]
    return {
        t.s.TEST: [
            q._replace(uid="confirm-" + q.uid, group="confirm-" + q.group)
            for q in original
        ]
    }


def spec():
    return {
        **t.spec(),
        "generator": checksum(t.SCRIPT),
        "replication": checksum(SCRIPT),
        "frozen": [
            read(p)["digest"]
            for p in (
                d.READY,
                gate.READY,
                t.SEAL,
                trial.sealed().marker(c.RESET, t.LONG),
            )
        ],
        "deployments": {m: deployment(m)[1] for m in ARMS},
    }


@cache
def study():
    runner = j.d.previous.isolate(t)
    runner.SCRIPT, runner.ROOT, runner.SEAL = SCRIPT, ROOT, SEAL
    runner.ARMS = ARMS
    runner.spec, runner.generate, runner.deployment = spec, generate, deployment
    return runner


def distinct():
    old = {q.prompt for rows in t.s.study().values() for q in rows}
    old.update(q.prompt for q in t.d.t.rep.x.panel().study()[t.s.TEST])
    for panel in (t.panel().study(), t.generate(next_step.SEED)):
        old.update(q.prompt for q in panel[t.s.TEST])
    current = study().panel().study()[t.s.TEST]
    if any(q.prompt in old for q in current) or len({q.prompt for q in current}) != t.N:
        raise ValueError("Overlapping study")
    return current


def seal():
    d.checked(verify=True)
    gate.checked(verify=True)
    study().panel().freeze()
    distinct()


def jobs():
    from campaign import Work

    z = study()
    prev = [d.READY, gate.READY, trial.sealed().marker(c.RESET, t.LONG)]
    yield Work(
        "entry-confirm-seal", SEAL, ("python3", "-B", SCRIPT.name, "seal"), tuple(prev)
    )
    for mode in (t.DIRECT, t.TEACHER, t.LONG):
        for item in z.jobs(mode):
            name = item.key.replace("recipient-transfer-", "entry-confirm-")
            yield Work(
                name,
                item.marker,
                item.command,
                tuple(dict.fromkeys((*item.requires, *prev))),
            )
            prev.append(item.marker)


def decision(target, refs, validity, cost, indices):
    a, rev = "answer", "reversal"
    return all(
        len(refs[d.ANSWER][a] & target[a]) > len(refs[m][a] & target[a])
        and len(refs[d.ANSWER][rev] & target[rev]) >= len(refs[m][rev] & target[rev])
        and validity[d.ANSWER] >= validity[m]
        and cost[d.ANSWER] <= cost[m]
        for m in indices
    )


def report():
    if not SEAL.is_file():
        return []
    z = study()
    teacher = z.teacher()
    v = z.student()
    if not teacher.marker(t.s.TEST).is_file():
        return []
    qs = distinct()
    gold = teacher.checked(t.s.TEST)
    costs = [
        row(
            t.LONG,
            t.TEACHER,
            sum(x[2] for x in gold["rows"]),
            "—",
            f"{sum(gold['seconds']):.2f}",
        )
    ]
    results, moves, bands = [], [], []
    rules = []
    for mode in (t.DIRECT, t.LONG):
        if not v.marker(c.RESET, mode).is_file():
            continue
        v.checked(c.RESET, mode)
        docs = {m: v.checked(m, mode) for m in ARMS[:-1]}
        if len({p["tokens"] for p in docs.values()}) != 1:
            raise ValueError("Unexpected prefix change")
        cost = {m: sum(q[2] for q in data["rows"]) for m, data in docs.items()}
        for m, o in docs.items():
            costs.append(
                row(
                    mode,
                    m,
                    cost[m],
                    f"{sum(o['buffers'].values()):.2f}",
                    f"{o['seconds']:.2f}",
                )
            )
        for tag, kinds in (
            ("all", t.KINDS),
            ("changed", t.KINDS[1:]),
            *((k, [k]) for k in t.KINDS),
        ):
            groups = [sorted({q.group for q in qs if q.kind == k}) for k in kinds]
            ref = scoring.score(qs, gold["rows"], kinds)
            records = {
                m: scoring.score(qs, data["rows"], kinds) for m, data in docs.items()
            }
            for m, (stats, _) in records.items():
                results.append(row(mode, tag, m, *stats))
            if mode == t.DIRECT:
                results.append(row(t.LONG, tag, t.TEACHER, *ref[0]))
            if tag not in ("all", "changed"):
                continue
            targets = {m: v[1] for m, v in records.items()}
            for m in ARMS[2:-1]:
                for base in (
                    (c.BASE, d.ZERO)
                    if m in d.ARMS and m != d.ZERO
                    else (c.BASE, POST)
                    if m == CONTEXT
                    else (c.BASE,)
                ):
                    for unit, counts in scoring.movements(records, base, m, ref):
                        moves.append(row(mode, tag, base, m, unit, *counts))
                        if unit in ("answer", "reversal"):
                            delta = resample.change(
                                groups,
                                targets[base][unit],
                                targets[m][unit],
                                ref[1][unit],
                            )
                            bands.append(
                                row(mode, tag, base, m, unit, *resample.describe(delta))
                            )
            if mode == t.LONG and tag == "all":
                passed = decision(
                    ref[1],
                    targets,
                    {m: v[0][1] for m, v in records.items()},
                    cost,
                    (c.BASE, d.ZERO),
                )
                rules.append(
                    "Direct-state shift at 768 tokens "
                    + ("passed" if passed else "failed")
                    + " the prespecified test of retention, reversals, validity and token use."
                )
            if mode == t.DIRECT and tag == "changed":

                counts = {
                    m: len(ref[1]["reversal"] & targets[m]["reversal"])
                    for m in (CONTEXT, POST, c.BASE)
                }
                passed = counts[CONTEXT] > max(counts[POST], counts[c.BASE])
                rules.append(
                    "Context suppression "
                    + ("passed" if passed else "failed")
                    + " the non-parcel reversal test at 24 tokens."
                )
    return [
        TITLE
        + " [Design](ACTIVATIONS.md#do-the-modest-gains-repeat-on-a-second-set-of-384-questions). Padded is the 2.98B reference and Eight is the unchanged 2.28B cut. Changed excludes parcels. Right and Wrong count premise reversals, Both requires both instructions and Complete requires all twelve replies. "
        + " ".join(rules),
        "",
        *table(
            "Mode/Family/File/Asked/Valid/Correct/Right/Wrong/Both/Complete", results, 3
        ),
        "Matched teacher successes by unit.",
        "",
        *table(
            "Mode/Family/From/File/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            moves,
            5,
        ),
        "Net changes with descriptive central 95% ranges from resampling groups within task.",
        "",
        *table("Mode/Family/From/File/Unit/Groups/Up/Tie/Down/Net/Low/High", bands, 5),
        "Generation costs excluding load. The teacher had 768 tokens.",
        "",
        *table("Mode/File/Tokens/MiB/Seconds", costs, 2),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode = sys.argv[1]
        if mode == "seal":
            seal()
        elif mode == t.TEACHER:
            study().teacher().run()
        else:
            study().student().run(sys.argv[2], mode)
