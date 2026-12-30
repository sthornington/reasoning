"""Track behavior on shared teacher successes before and after scale transfer."""

from collections import Counter
from statistics import mean

import dense_cue_report as cue
import dense_decision_report as decisions
import dense_offset_report as offset
import dense_reversal_trial as reversal
import dense_scale_pairs as paired_tools
import dense_scale_trial as t
from dense_static_reason import verdicts as verdict_trials
from followups import row
from width_study import read

e, v, h, i = t.e, t.v, t.h, t.i
f = e.fit


def reactions(rows, common, solved):
    pairs = {}
    for item in rows:
        pairs.setdefault(item["uid"].rsplit("-", 1)[0], []).append(item)
    if not common <= pairs.keys() or any(len(items) != 2 for items in pairs.values()):
        raise ValueError("Changed pair coverage")
    counts = Counter()
    for uid in common:
        a, b = pairs[uid]
        hits = int(a["correct"]) + int(b["correct"])
        same = a["pred"].strip().casefold() == b["pred"].strip().casefold()
        if (hits == 2) != (uid in solved) or hits == 2 and same:
            raise ValueError("Inconsistent paired score")
        if hits == 2:
            counts["kept"] += 1
        elif not (a["done"] and b["done"]):
            counts["unfinished"] += 1
        elif same:
            counts["same"] += 1
        elif hits:
            counts["one"] += 1
        else:
            counts["neither"] += 1
    return [
        len(common),
        *(counts[label] for label in ("kept", "unfinished", "same", "one", "neither")),
    ]


def versions(k, mode, panel):
    source = i.marker(k, i.BARE, mode)
    if not source.exists():
        return
    yield "bare", source, i.checked(i.key(k, i.BARE), mode, inputs=panel)
    for arm in t.ORDER + t.FOLLOWUP:
        dest = t.marker(k, arm, mode)
        if dest.exists():
            yield arm, dest, t.checked(t.key(k, arm), mode, inputs=panel)
    trial = verdict_trials
    for arm in trial.ORDER:
        dest = trial.marker(k, arm, mode)
        if dest.exists():
            yield arm, dest, trial.checked(trial.key(k, arm), mode, inputs=panel)


def behavior():
    if not any(i.marker(k, i.BARE, v.THINK).exists() for k in f.CUTS):
        return []
    panel = h.dataset()
    wide = h.checked(i.c.PARENT, panel)
    teacher = h.checked(h.TEACHER, panel)
    questions = panel[0][0]
    rows, games, length = [], [], []
    for k in f.CUTS:
        for arm, file, hits in versions(k, v.THINK, panel):
            doc = read(file)
            for task in ("unaided", *h.UNAIDED, "evidence"):
                common = wide[task] & teacher[task]
                draw = [
                    {q.uid.rsplit("-", 1)[0] for q in questions[j : j + 112]}
                    for j in (0, 112)
                ]
                if len(draw[0] | draw[1]) != 112 or not common <= draw[0] | draw[1]:
                    raise ValueError("Overlapping draws")
                stats = reactions(doc["rows"], common, hits[task])
                rows.append(
                    row(
                        k,
                        arm,
                        task,
                        *stats,
                        *(
                            f"{len(part & common & hits[task])}/{len(part & common)}"
                            if part & common
                            else "—"
                            for part in draw
                        ),
                    )
                )
            both = wide["games"] & teacher["games"]
            lost = both - hits["games"]
            failures = Counter(
                len(g["moves"]) for g in doc["games"] if g["uid"] in lost
            )
            if sum(failures.values()) != len(lost):
                raise ValueError("Unaccounted game")
            games.append(
                row(
                    k,
                    arm,
                    len(both),
                    len(both) - len(lost),
                    *(failures[x] for x in range(3)),
                )
            )
            states = [x[1] for _, batch in doc["calls"] for x in batch][
                : len(questions)
            ]
            yes = [q["correct"] for q in doc["rows"]]
            length.append(
                row(
                    k,
                    arm,
                    sum(yes),
                    *(states.count(x) for x in ("closed", "early", "limit")),
                    sum(
                        hit for hit, s in zip(yes, states, strict=True) if s == "limit"
                    ),
                )
            )
    return [
        "### Which reasoning pairs survive the physical cut?",
        "",
        "Start with pairs solved by both the 120B teacher and the wider student without its search adapter. Every pair requires different answers after a premise changes. Kept means both answers were correct. Each lost pair is counted once. Check first for an unfinished response, then for identical final answers ignoring case and surrounding spaces. For differing answers, count whether one or neither was correct. The last columns show kept pairs out of the shared successes on each draw. Unaided combines six skills.",
        "",
        "| Cut | File | Test | Shared | Kept | Unfinished | Same answer | Changed, one right | Changed, both wrong | First draw | Second draw |",
        "|---|---|---|" + "---:|" * 8,
        *rows,
        "",
        "Bare uses the compact base alone. All files here run independently with a limit of 768 tokens. The 224 individual questions include supplied evidence. Closed counts responses that ended their own work, Early counts a stop before the end marker and Limit counts responses where the controller closed work at 741 tokens.",
        "",
        "| Cut | File | Correct | Closed | Early | Limit | Correct at limit |",
        "|---|---|" + "---:|" * 5,
        *length,
        "",
        "On games won by both references, classify the first failure by how many valid tests the model completed before losing. The final order uses the observations of both tests.",
        "",
        "| Cut | File | Shared | Kept | First test failed | Second test failed | Final order failed |",
        "|---|---|" + "---:|" * 5,
        *games,
        "",
    ]


def measure(vals):
    n = sum(x[2] for x in vals)
    return [
        n,
        mean(x[0] for x in vals),
        mean(x[1] for x in vals),
        sum(x[3] for x in vals),
        sum(x[4] for x in vals),
    ]


def diagnostics():
    if not any(f.marker(k).exists() for k in f.CUTS):
        return []
    rows = []
    costs = []
    for k in f.CUTS:
        if not f.marker(k).exists():
            continue
        train = f.checked(k)
        records = {"bare": train["start"], e.OWN: train["end"]}
        if e.marker(k).exists():
            data = e.records(k)
            if (
                data["bare"] != train["start"]
                or data["files"][e.OWN]["probe"] != train["end"]
            ):
                raise ValueError("Deployment did not reproduce scale fit")
            for arm, info in data["files"].items():
                records[arm] = info["probe"]
                costs.append(
                    row(
                        k,
                        arm,
                        f"{info['changed']:,}",
                        f"{info['gain_rms']:.6f}",
                        f"{t.p.PARAMS:,}",
                        f"{t.p.SIZE:,}",
                    )
                )
        for arm, record in records.items():
            for skill in f.SKILLS:
                n, kl, ce, match, correct = measure(record["scores"][skill])
                rows.append(
                    row(k, arm, skill, n, f"{kl:.5f}", f"{ce:.5f}", match, correct)
                )
    out = [
        "### Can two cuts use the same scale changes?",
        "",
        "The [scale experiment](ACTIVATIONS.md#can-a-scale-edit-transfer-between-two-physical-cuts) changes only the common groups in the 26 down projections. Bare has no edits. Own learns from the same cut. Moved uses changes from the other layout by original group number. Cycled shifts the same values among groups in each layer and output row. The student has no adapter in any of these conditions.",
        "",
        "Scores use withheld training examples with preceding tokens supplied. KL measures divergence from the wider student, with its adapter active for tool calls and puzzles only. Loss uses verified tokens. Lower is better for both. Match counts agreement with the wider student's leading token. Correct counts agreement with the verified token. The sample includes six arithmetic pairs and two ordering pairs. This does not measure independent calculation.",
        "",
        "| Cut | File | Skill | Positions | KL | Loss | Match | Correct |",
        "|---|---|---|" + "---:|" * 5,
        *rows,
        "",
    ]
    if costs:
        out.extend(
            [
                "Each listed file reproduced its intervention on reloading. Changed counts modified scale fields. RMS measures the root mean square change in multiplier across all blocks, including those held fixed.",
                "",
                "| Cut | File | Changed | RMS | Parameters | Bytes |",
                "|---|---|" + "---:|" * 4,
                *costs,
                "",
            ]
        )
    return out


def crossed_counts(reference, cc, cl, lc, ll):
    """First letter selects the cut, second the origin of the scale changes."""
    a, b, c, d = (reference & hits for hits in (cc, cl, lc, ll))

    def change(old, new):
        return f"+{len(new - old)} / −{len(old - new)}"

    interaction = Counter(
        int(uid in a) - int(uid in b) - int(uid in c) + int(uid in d)
        for uid in reference
    )
    return (
        len(reference),
        len(a & b & c & d),
        len(a | b | c | d),
        change(a, c),
        change(b, d),
        change(a, b),
        change(c, d),
        interaction[1] + interaction[2],
        interaction[-1] + interaction[-2],
        len(a) + len(d) - len(b) - len(c),
    )


def crossed_report(gold, trials, panel):
    versions = {
        (cut, arm): results for cut, runs in trials.items() for arm, _, results in runs
    }
    order = (
        (t.p.CONDITIONAL, e.OWN),
        (t.p.CONDITIONAL, e.MOVED),
        (t.p.LOCAL, e.MOVED),
        (t.p.LOCAL, e.OWN),
    )
    if not set(order) <= versions.keys():
        return []
    cases = [gold, *(versions[key] for key in order)]
    rows = []
    if panel is None:
        catalog = read(paired_tools.g.h.x.h.SNAPSHOT)
        for task in paired_tools.TESTS:
            pairs = paired_tools.keys(task, catalog)
            hits = [case[task] for case in cases]
            rows.append(row(task + " singles", *crossed_counts(*hits)))
            complete = [paired_tools.paired(pairs, x) for x in hits]
            rows.append(row(task + " pairs", *crossed_counts(*complete)))
        title = "Which tool successes depended on the source of the scale changes?"
    else:
        questions = panel[0][0]
        draws = [
            {q.uid.rsplit("-", 1)[0] for q in questions[j : j + 112]} for j in (0, 112)
        ]
        if any(len(x) != 56 for x in draws) or draws[0] & draws[1]:
            raise ValueError("Incomplete or overlapping reasoning draws")
        for task in ("unaided", *h.UNAIDED, "evidence", "games"):
            hits = [case[task] for case in cases]
            rows.append(row(task, *crossed_counts(*hits)))
            if task == "unaided":
                if not set.union(*hits) <= set.union(*draws):
                    raise ValueError("Unrecognized reasoning pair")
                for j, draw in enumerate(draws, 1):
                    counts = crossed_counts(*(draw & x for x in hits))
                    rows.append(row("unaided draw " + str(j), *counts))
        title = "Which reasoning successes depended on the source of the scale changes?"
    return [
        "### " + title,
        "",
        "Each row covers only cases the 120B teacher solved. All counts cases solved by all four files. Any counts those solved by at least one. We changed one factor at a time from Conditional (C) to Local (L). Each cell shows successes gained and lost on the same cases. The first two changes replace 49 retained groups while fixing the scale changes on 549 common groups. The next two replace the scale changes while fixing the groups.",
        "",
        "Own and Moved count cases where more of the two files using their own or the other cut’s scales succeeded, respectively. Ties count in neither. Net is total successes with own scales minus total successes with transferred scales. One case can contribute twice. These are descriptive comparisons on reused development tests.",
        "",
        "| Test | Teacher | All | Any | Swap groups, C scales | Swap groups, L scales | Swap scales, C groups | Swap scales, L groups | Own | Moved | Net |",
        "|---|" + "---:|" * 10,
        *rows,
        "",
    ]


def deployment(mode, teachers):
    if not any(t.marker(k, e.OWN, mode).exists() for k in f.CUTS):
        return []
    tools = mode == v.TOOLS
    panel = None if tools else h.dataset()
    gold = teachers()[1] if tools else h.checked(h.TEACHER, panel)
    wide = v.checked(t.p.BASE, mode) if tools else h.checked(i.c.PARENT, panel)
    skills = (
        ("search", "reading") if tools else ("unaided", *h.UNAIDED, "evidence", "games")
    )
    rows = []
    costs = []
    trials = {}
    for k in f.CUTS:
        if not t.marker(k, e.OWN, mode).exists():
            continue
        trials[k] = list(versions(k, mode, panel))
        for arm, file, results in trials[k]:
            if arm == "bare":
                before = results
            for task in skills:
                x, b, y, w = results[task], before[task], gold[task], wide[task]
                rows.append(
                    row(
                        k,
                        arm,
                        task,
                        len(x),
                        len(x - b),
                        len(b - x),
                        len(y),
                        len(y & x),
                        len(y - x),
                        len(y & (b - x)),
                        len(x - y),
                        len(w),
                        len(w - x),
                    )
                )
            doc = read(file)
            data = doc["data"] if tools else doc
            seconds = (
                sum(data[g]["seconds"] for g in ("first", "second"))
                if tools
                else sum(j for j, _ in data["calls"])
            )
            costs.append(
                row(k, arm, f"{sum(data['buffers'].values()):,.2f}", f"{seconds:,.2f}")
            )
    return [
        "### Can the scale changes support tool use without an adapter?"
        if tools
        else "### Can the scale changes restore independent calculation?",
        "",
        "Each file has 2,631,564,288 parameters and occupies 1,258,392,480 bytes. No adapters are loaded in the compact models. Bare is the unedited cut. Reopen must reproduce it exactly. Own is the original evenly sampled edit. Decision and Nearby change sample placement. Repeat-even must reproduce Own exactly. Gained and Lost compare with Bare. Kept, Missed and Extra compare with the 120B teacher. Shared lost counts teacher successes Bare solved and this file missed.",
        "",
        "Students have 24 tokens per action on 192 searches and 48 readings. The wider comparator has its search adapter active. The teacher has up to 768 tokens per action."
        if tools
        else "Each model has 768 tokens per turn. Unaided covers 96 pairs over six skills. Evidence has 16 pairs. Games require two tests and a final answer in each of 24 games. The wider comparator has no adapter.",
        "",
        "| Cut | File | Test | Solved | Gained | Lost | Teacher | Kept | Missed | Shared lost | Extra | Wider | Missed wider |",
        "|---|---|---|" + "---:|" * 10,
        *rows,
        "",
        "Buffers are runtime allocations. Time sums generation calls on this panel.",
        "",
        "| Cut | File | MiB | Seconds |",
        "|---|---|---:|---:|",
        *costs,
        "",
        *(paired_tools.report(gold, wide, trials) if tools else []),
        *crossed_report(gold, trials, panel),
    ]


def verdicts():
    study = reversal.fit
    rows = []
    for k in f.CUTS:
        if study.marker(k).exists():
            data = study.records(k)
            for arm in (e.OWN, *study.ARMS):
                probes = data["probes"][arm]
                n, ordered, both, stable, midpoint, difference = study.stats(probes)
                file = data["files"].get(arm, {})
                rows.append(
                    row(
                        k,
                        arm,
                        f"{file.get('edited', 0):,}",
                        f"{file.get('rms', 0):.6f}",
                        f"{data['error']:.2e}",
                        n,
                        ordered,
                        both,
                        stable,
                        f"{midpoint:.3f}",
                        f"{difference:.3f}",
                    )
                )
    if not rows:
        return []
    return [
        "### Can a final layer edit recover the change of verdict?",
        "",
        "The [last layer experiment](ACTIVATIONS.md#can-the-last-feed-forward-activations-restore-opposite-verdicts) fits only on 32 earlier batches. Directed targets opposite verdicts and removes their shared bias. Center only targets the bias. Rotate moves the same Directed adjustments to other groups in each row. Changed counts scale fields that differ from Own after rounding. RMS measures the fractional edit on the shared fields. Error is the largest relative discrepancy in reconstructing the projection before fitting. Reloading each file reproduced its probe results and removing the edits restored the original file's predictions.",
        "",
        "On six separate batches we supply the correct history. Each batch has three opposite verdict pairs and three command pairs. Ordered counts verdict pairs where the preference between the two possible tokens moved in the right direction. Both requires both correct tokens to win over the entire vocabulary. Stable requires both command tokens to win on the command pairs. Offset averages the absolute midpoint of the verdict logit differences. Contrast averages half the difference in the correct direction. Multiple pairs can share evidence within a batch. These are diagnostics only.",
        "",
        "| Cut | File | Changed | RMS | Error | Pairs | Ordered | Both | Stable | Offset | Contrast |",
        "|---|---|" + "---:|" * 9,
        *rows,
        "",
    ]


def report(teachers):
    return [
        *behavior(),
        *diagnostics(),
        *decisions.report(),
        *verdicts(),
        *deployment(v.TOOLS, teachers),
        *deployment(v.THINK, teachers),
        *cue.report(teachers),
        *offset.report(teachers),
    ]
