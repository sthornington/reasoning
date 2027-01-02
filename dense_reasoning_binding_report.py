"""Report decoder diagnostics, reversible deployment, matched free play and swaps."""

from statistics import mean

import dense_reasoning_binding_factors as factors
import dense_reasoning_binding_replay as replay
import dense_reasoning_binding_swap as intervention
import dense_reasoning_choice_checks as games
import dense_reasoning_lattice_report as general
from dense_channel_report import table
from followups import row

study, e, g = intervention.test, intervention.e, intervention.g
d, t = e.d, e.t
ANCHOR = "can-the-student-separate-the-exit-from-the-clause-position"


def milestones():
    yield factors.u.DONE
    yield factors.DONE
    for trial in study.switch.jobs():
        yield trial.marker
    for trial in replay.jobs():
        yield trial.marker
    for job in (
        d.job(),
        e.capture.job(),
        *e.jobs(),
        *study.jobs(),
        *intervention.jobs(),
    ):
        yield job.marker
    for group in study.SETS:
        unit = study.game(group)
        for pair in g.parts():
            yield unit.trial(g.TEACHER, *pair).marker(g.DIRECT)


def transfers():
    free, costs, comparison, overlap = [], [], [], []
    solved = {}
    for group in study.SETS:
        unit = study.game(group)
        for arm in (*study.ARMS, g.TEACHER):
            if unit.marker(arm).exists():
                info = unit.checked(arm)
                modes = unit.modes(arm)
            elif arm == g.TEACHER and all(
                unit.trial(arm, *pair).marker(g.DIRECT).exists()
                for pair in unit.parts()
            ):
                modes = [g.DIRECT]
            else:
                continue
            if arm != g.TEACHER:
                costs.append(
                    row(
                        group,
                        arm,
                        g.e.s.TEXT,
                        info["bytes"],
                        info["peak"],
                        *(info["buffers"][s] for s in ("model", "KV", "compute")),
                        f"{info['start']:.2f}",
                    )
                )
            for mode in modes:
                wins, _ = games.outcomes(arm, mode, unit)
                calls = tokens = stops = 0
                seconds = 0.0
                for pair in unit.parts():
                    _, opening, follow, elapsed = unit.trial(arm, *pair).checked(mode)
                    calls += len(opening) + len(follow)
                    tokens += sum(n for _, n, _ in opening + follow)
                    stops += sum(not stop for _, _, stop in opening + follow)
                    seconds += elapsed
                free.append(
                    row(
                        group,
                        arm,
                        mode,
                        *(len(x) for x in wins.values()),
                        calls,
                        tokens,
                        stops,
                        f"{seconds:.2f}",
                    )
                )
                solved[group, arm, mode] = wins
    if not free:
        return []
    for arm in (*study.ARMS, g.TEACHER):
        for mode in study.game(study.SAME).modes(arm):
            a, b = (solved.get((group, arm, mode)) for group in study.SETS)
            if a is not None and b is not None:
                for layout, old in a.items():
                    new = b[layout]
                    overlap.append(
                        row(
                            arm,
                            mode,
                            layout,
                            len(old),
                            len(new),
                            len(old & new),
                            len(old - new),
                            len(new - old),
                        )
                    )
    for group in study.SETS:
        for mode in g.modes(g.TEACHER):
            ref = solved.get((group, g.TEACHER, mode))
            if ref is None:
                continue
            for arm in study.ARMS:
                student = solved.get((group, arm, g.DIRECT))
                if student is None:
                    continue
                for layout, teacher in ref.items():
                    got = student[layout]
                    comparison.append(
                        row(
                            group,
                            mode,
                            arm,
                            layout,
                            len(teacher),
                            len(teacher & got),
                            len(teacher - got),
                            len(got - teacher),
                        )
                    )
    return [
        "**Matched free play on independent rooms**",
        "",
        "The two panels use identical rooms, scanners and assignments. Only the signal words change. Each layout requires both signals and all three wordings after earning the observation. All requires passing all four layouts. The two panels share all 24 rooms. Each model earns its own turns. Calls and time include both turns. The direct limit is 24 tokens per move and the deliberating limit is 768.",
        "",
        *table(
            "Signals/Model/Mode/Plain/Relabel/Reverse/Both/All/Calls/Tokens/Unfinished/Seconds",
            free,
            3,
        ),
        *table(
            "Signals/Model/Parameters/Bytes/Peak server bytes/CUDA model MiB/KV MiB/Compute MiB/Startup seconds",
            costs,
            2,
        ),
        *(
            table("Model/Mode/Layout/Colors/Nouns/Both sets/Lost/Gained", overlap, 3)
            if overlap
            else []
        ),
        *(
            table(
                "Signals/Teacher budget/Student/Layout/Teacher solved/Kept/Lost/Student only",
                comparison,
                4,
            )
            if comparison
            else []
        ),
    ]


def swaps():
    tests, detail = [], []
    for arm in intervention.ARMS:
        if not intervention.marker(arm).exists():
            continue
        data = intervention.checked(arm)
        codes = [v for _, v in t.requests()[:2]]
        for group, start in zip(study.SETS, (0, 192), strict=True):
            examples = intervention.inventory()[start : start + 192]
            labels = [label for _, label in examples]
            part = data[start : start + 192]
            for name, avg, lo, hi, count in intervention.summarize(part, labels):
                tests.append(
                    row(arm, group, name, *(f"{v:.4f}" for v in (avg, lo, hi)), count)
                )
            for j, change in enumerate(intervention.EDITS):
                correct = sum(
                    u[j][0] == codes[int(label == "B")]
                    for u, label in zip(part, labels, strict=True)
                )
                effect = mean(
                    u[j][1] * (1 if label == "A" else -1)
                    for u, label in zip(part, labels, strict=True)
                )
                detail.append(
                    row(
                        arm,
                        group,
                        change,
                        correct,
                        f"{effect:.4f}",
                        f"{mean(u[j][2] for u in part):.6g}",
                    )
                )
    if not tests:
        return []
    return [
        "**Does moving the eight proposed channels change the exit?**",
        "",
        "The probe uses only the first wording and supplies the observation. The other eight channels that compensate for the old preference stay fixed. The signal donor changes the observation. Its matched control also exchanges the labels, leaving the correct answer unchanged. The relabel donor reverses the answer by changing just the exit labels. Its matched control changes clause order alone. Matched controls move the same distance in activation space as their corresponding donors. The effect is the correct exit margin after the matched control minus that after the answer-changing swap. Intervals resample 24 rooms with both signals and every layout kept together.",
        "",
        *table("Model/Signals/Change/Mean effect/Low/High/Positive rooms", tests, 3),
        "Correct counts the original target as top token among all tokens on 192 histories. Distance is the mean Euclidean displacement. Unscaled controls are also shown. Every rollback must restore the complete vocabulary scores exactly.",
        "",
        *table("Model/Signals/Donor/Correct/Mean margin/Distance", detail, 3),
    ]


def wording_table():
    rows = []
    routing = []
    for fresh, panel in ((False, "familiar"), (True, "unfamiliar")):
        old = t.fresh.game() if fresh else g
        unit = e.gameplay(fresh)
        for arm in (e.PARENT, *e.ARMS, *study.switch.ARMS):
            model = old if arm == e.PARENT else unit
            if arm in study.switch.ARMS:
                model = study.switch.gameplay(fresh)
            if not model.marker(arm).exists():
                continue
            model.checked(arm)
            if arm != e.PARENT:
                previous, _ = games.outcomes(e.PARENT, g.DIRECT, old)
                current, _ = games.outcomes(arm, g.DIRECT, model)
                common = previous[g.PLAIN] & previous[g.BOTH]
                opposite = current[g.RELABEL] & current[g.ORDER]
                routing.append(
                    row(panel, arm, len(common), len(opposite), len(common & opposite))
                )
            for form in g.b.FORMS:
                counts = []
                earned = 0
                for layout in g.LAYOUTS:
                    values, _, exits, _ = model.trial(arm, layout, form).checked(
                        g.DIRECT
                    )
                    counts.append(sum(right for _, right in values.values()))
                    earned += len(exits)
                rows.append(row(panel, arm, form, earned, *counts))
    if not rows:
        return []
    return [
        "**Which wording changed the decision?**",
        "",
        "Each layout has 48 possible exits in each wording. Earned counts exits reached out of 192. Replication and rephrased are the two scanner instruction forms used for fitting. Third changes only the scanner wording.",
        "",
        *table("Panel/File/Scanner wording/Earned/Plain/Relabel/Reverse/Both", rows, 3),
        *(
            [
                "A retrospective calculation combines the previous file on both A-first layouts with a candidate on the two B-first layouts. The intersection counts the rooms that would pass with that external choice of file. It uses two files and the known order. This is a diagnostic of complementary strengths.",
                "",
                *table(
                    "Panel/Candidate/Previous A first/Candidate B first/Intersection",
                    routing,
                    2,
                ),
            ]
            if routing
            else []
        ),
    ]


def replay_table():
    rows = []
    for arm in replay.ARMS:
        if not replay.marker(arm).exists():
            continue
        for group, stats in replay.results(arm).items():
            rows.append(row(arm, group, *stats[:6], *(f"{v:.5f}" for v in stats[6:])))
    if not rows:
        return []
    return [
        "Native replay on the same 960 supplied training steps requires identical gated outputs outside the changed sixteen. Each score uses the best token in the whole vocabulary. The last two columns measure movement in the A and B logits.",
        "",
        *table(
            "File/Step/Count/Before/After/Lost/Gained/Changed/RMS drift/Peak drift",
            rows,
            2,
        ),
    ]


def selective(assessment):
    switch = study.switch
    if not switch.DONE.exists():
        return []
    switch.experiment().checked()
    rows = []
    if factors.DONE.exists():
        for panel, form, name, hits, margin in factors.checked():
            rows.append(row(panel, form, name, hits, f"{margin:.4f}"))
    return [
        "**Where did the order estimate fail?**",
        "",
        "These diagnostic inputs come from the two broad panels after the product edit was tested. Every rule in this subset mentions A first. A first measures sensitivity on these cases, with no B-first examples. Each row has 48 observations. Margin is the mean signed score before encoding the fitted directions as weights. Position and the correct exit agree here. The inputs are runtime measurements on the previous model.",
        "",
        *(table("Panel/Wording/Factor/Correct/Mean margin", rows, 3) if rows else []),
        "The conditional edit applies a correction when the predicted B-first score is strong. It uses the same sixteen channels. Controls replace the clause score with a direct letter score, deliberately take the wrong direction or act on A-first evidence instead. The following comparisons use the same games, broad tasks and previous model.",
        "",
        *general.comparisons(
            assessment, True, decisions=switch, parent=(e.PARENT, e.m.runtime())
        ),
    ]


def report(assessment):
    if not d.DONE.exists():
        return []
    rows = []
    for col, split, name, correct, position, _ in d.checked():
        rows.append(
            row(
                col,
                "none" if name == "native" else split,
                name,
                *correct,
                position[0],
                position[-1],
            )
        )
    out = [
        f"**Can the student separate the exit from the clause position?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "The native row gives the previous edit’s choice after a supplied scan. The other rows fit a new linear readout on the inputs to the last down projection. Hold out one room, the same unordered pair of words, or every room containing either test word. The last split trains on 10 to 18 rooms. Exit learns the winning letter. Position learns whether the matching rule appears first. Sham flips the letter for half the 16 distinct word pairs. The column selections came from the earlier study on this training set and stay fixed across folds.",
        "",
        "Each target has 384 decisions covering two prompt wordings, four layouts, two observations and 24 rooms. Each layout counts rooms with four correct decisions. All requires all 16 for a room. Position hits and position all treat a positive score as choosing the first clause. These are diagnostic fits on prior training rooms. No scanner or stop is generated.",
        "",
        *table(
            "Channels/Exclusion/Readout/Exit hits/Plain/Relabel/Reverse/Both/All/Position hits/Position all",
            rows,
            3,
        ),
    ]
    if not e.DONE.exists():
        return out
    doc = e.checked()
    out += [
        "**The input to the gated layer**",
        "",
        "At the earlier normalized input, exclude every training room containing either test word. Position and order count the correct clause position and whether A comes first, respectively. Direct and product count the winning exit. Product combines the two independently fitted scores by multiplication.",
        "",
        *table(
            "Readout/Hits/Plain/Relabel/Reverse/Both/All",
            [row(name, *v) for name, v in doc["holdouts"].items()],
            1,
        ),
        f"All interventions reuse 16 channels. Their largest observed absolute activation before editing was {doc['quiet']:.5g} across 1,584 distinct training steps. Eight channels compute the proposed preference. Eight compensate for the old preference. The mute control removes the sixteen contributions. The following estimates use decoded coefficients, fixed normalization and only the two exit scores on training inputs. Drift measures the unnormalized changes to these two scores on 1,200 other steps. The norm covers only the changed down columns.",
        "",
        *table(
            "Installed file/Hits/Plain/Relabel/Reverse/Both/All/Edit norm/RMS drift/Peak drift",
            [
                row(
                    arm,
                    *r["exits"],
                    f"{r['norm']:.4f}",
                    *(f"{v:.5g}" for v in r["drift"]),
                )
                for arm, r in doc["edits"].items()
            ],
            1,
        ),
        *replay_table(),
        *wording_table(),
        *transfers(),
        *swaps(),
        *general.comparisons(
            assessment, True, decisions=e, parent=(e.PARENT, e.m.runtime())
        ),
        *selective(assessment),
    ]
    return out
