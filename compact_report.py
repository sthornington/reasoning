"""Separate effects of physical width changes, preserved head interventions and quantization."""

from statistics import mean

from compact_transfer import ROOT, models, probes, verify
from condition_report import score
from condition_study import check, file
from dispatch_portable import BASE, FORMATS, checked, matched, prose_results
from dispatch_study import ROOT as LOOKUP
from dispatch_study import outcomes
from followups import row, wins
from skills_probe import LAB, digest
from tool_slots import ROOT as SLOTS
from tool_slots import checked as trials
from width_study import SEEDS, read


def report_cases(name):
    identity = read(LAB / name / "export.json")["digest"]
    data = check(read(file(name, "test", "direct")), "test", "direct", identity)
    return score(data["rows"])


def intervention(seed, name, identity, title):
    data = read(ROOT / name / "intervention.json")
    if data["model"] != identity:
        raise ValueError("Unmatched compressed probes")
    for k, _, scan in probes(seed):
        item = data[k]
        if item["scan"] != digest(scan):
            raise ValueError("Wrong scan used for comparison")
        if k == "lookup":
            keys = ("Request catalog", "Request month")
        else:
            keys = ("No calls", "One call")
        for i, question in enumerate(keys):
            cells = []
            for arm in ("baseline", "selected", "random", "reverse"):
                cells.append(f"{mean(v[i] for v in item[arm]):+.2f}")
            yield row(title, question, *cells)


def tool_rows(name, title, ref):
    if not (SLOTS / name / "complete.json").is_file():
        return
    data = trials(name)
    native = data["Prose", "independent"]["rows"]
    native_hits = wins(native)
    for fmt in ("Native", *FORMATS):
        if fmt == "Native":
            before = data["Name", "independent"]["rows"]
            rows = {
                "independent": native,
                "supplied": data["Prose", "supplied"]["rows"],
            }
        else:
            if not (BASE / name / fmt / "complete.json").exists():
                continue
            meta = checked(name, fmt)
            before = matched(name, fmt, meta)["independent"]
            rows = prose_results(name, fmt)
        active = rows["independent"]
        hit = wins(active)
        from research_trial import cases

        side = {q["uid"]: q["above"] for q in cases()}
        upper = sum(side[k] for k in hit)
        if ref and ref["digest"] != data["Prose", "independent"]["digest"]:
            raise ValueError("Mismatched MCP snapshot")
        missed = len(wins(ref["rows"]) - hit) if ref else "–"
        yield row(
            title,
            fmt,
            len(wins(before)),
            len(wins(active, "facts")),
            len(wins(active, "web")),
            len(hit),
            upper,
            len(hit) - upper,
            len(wins(active, paired=True)),
            len(wins(rows["supplied"])),
            missed,
            len(native_hits - hit),
            len(hit - native_hits),
        )


def results():
    physical, causal, tools = [], [], []
    if not (LOOKUP / "teacher/test.json").is_file():
        return []
    teacher = outcomes(read(LOOKUP / "teacher/test.json"), "test")[-1]
    reference = {k for k, v in teacher.items() if v}
    ref = (
        trials("teacher")["Prose", "independent"]
        if (SLOTS / "teacher/complete.json").is_file()
        else None
    )
    for seed in SEEDS:
        for name, title in models(seed).items():
            path = LAB / name / "compact.json"
            if not path.exists():
                continue
            identity = verify(name)
            meta = read(path)
            donor = meta["donor"]
            export = read(LAB / name / "export.json")
            original = read(LAB / donor / "export.json")
            saved = 1 - export["bytes"] / original["bytes"]
            if saved <= 0:
                raise ValueError("No physical reduction")
            if not file(name, "test", "direct").exists():
                continue
            _, claims, _, solved, groups = report_cases(name)
            *_, prior, prior_groups = report_cases(donor)
            scores = ["–", "–"]
            record = LOOKUP / name / "test.json"
            if record.exists():
                d = read(record)
                if d["model"] != identity:
                    raise ValueError("Stale lookup")
                all_correct = {k for k, v in outcomes(d, "test")[-1].items() if v}
                scores = [len(all_correct), len(reference - all_correct)]
            physical.append(
                row(
                    title,
                    f"{export['parameters'] / 1e9:.3f}",
                    f"{export['bytes'] / 1e9:.3f}",
                    f"{saved:.1%}",
                    len(solved),
                    len(solved - prior),
                    len(prior - solved),
                    claims,
                    len(groups),
                    len(prior_groups - groups),
                    *scores,
                )
            )
            if (ROOT / name / "intervention.json").exists():
                causal.extend(intervention(seed, name, identity, title))
            tools.extend(tool_rows(name, title, ref))
    out = [
        "## How much of the transferred behavior survives a smaller file?",
        "",
        "Starting from the 2.63B reader, we keep its attention weights fixed, including the lookup edit where present. We replace all 26 feed-forward blocks with blocks of a uniform width, reconstructed from their shared parent. The 5,120 and 3,072 channel versions use the same procedure. Three quarters of the channels are selected by activation energy. The remaining quarter is selected by how much output error each channel repairs beyond that set. A control shuffles the repair scores. Initial composition uses no training. Separate teacher fits are described below. The original source files stay read-only and the resulting model is loaded independently.",
        "",
        "We compare the reader alone, the mapped lookup transplant and a transplant trained at random heads. The 384 report decisions are development checks. Gains, losses and bytes saved use the matching wide model. Claims counts unsupported choices. Projects require all 16 decisions. Lookup is a different test of eight actions in each of 48 groups. Miss counts whole groups solved by the direct 120B teacher but lost after compression.",
        "",
    ]
    if not physical:
        return out + [
            "The first physical export awaits its independent evaluation.",
            "",
        ]
    out.extend(
        [
            "| Model | Params B | GB | Saved | Exact | Gained | Lost | Claims | Projects | Projects lost | Lookup | Miss |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *physical,
            "",
        ]
    )
    if causal:
        out.extend(
            [
                "### Are the same attention heads still useful?",
                "",
                "We repeat the signed 20% interventions at the original locations after narrowing, without selecting new heads. Baseline measures the unedited contrast in log odds. The last three columns give changes relative to that baseline. We require exact restoration after each intervention. The first two rows use 16 report projects and the next two use 32 lookup groups. A stronger contrast does not guarantee a correct action.",
                "",
                "| Model | Contrast | Baseline | Selected | Random | Reversed |",
                "|---|---|---:|---:|---:|---:|",
                *causal,
                "",
            ]
        )
    if tools:
        out.extend(
            [
                "### Can the standalone file still use both tools?",
                "",
                "Original uses the standard syntax example. The remaining scores use the same prose instructions and tool records on each runtime. At least and Below count correct decisions by threshold direction, twelve each. Pairs require both decisions on the same record. Read supplies the records. Miss compares to the direct teacher in prose. Lost and gained compare to the same native compressed checkpoint in prose. [Runtime measurements](reports/binding.md#do-tool-decisions-survive-export-and-quantization) report size, routing latency and buffers separately.",
                "",
                "| Model | Format | Original | Card | Month | Prose / 24 | At least | Below | Pairs / 12 | Read | Miss | Lost | Gained |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *tools,
                "",
            ]
        )
    for seed in SEEDS:
        out.extend(block_results(seed))
        out.extend(missing_results(seed))
    out.extend(teacher_results())
    return out


def block_results(seed):
    from compact_map import checked_map, predictions
    from compact_transfer import RESTORE, model
    from condition_report import interval

    if not (ROOT / str(seed) / "blocks.json").is_file():
        return []
    d = checked_map(seed)
    slopes = predictions(d["gradient"])
    original = mean(map(mean, d["baseline"]))
    ref = mean(map(mean, d["reference"]))
    counts = [
        sum(abs(mean(y)) > 0.001 for y in d["groups"][k]["change"])
        for k in ("same", "samerandom")
    ]
    out = [
        f"### Which feed-forward blocks recover correct actions for seed {seed}?",
        "",
        f"We average the log probability assigned to the correct first action among four legal choices. On 24 replication projects the uniform model scores {original:+.3f} and the wider reader scores {ref:+.3f}. Closer to zero is better. These scores leave out command syntax and arguments.",
        "",
        f"The largest absolute discovery slope is {max(map(abs, slopes)):.2g}. At equal width, changes larger than 0.001 in either direction occur on {counts[0]} of 24 projects with the mapped swap and {counts[1]} with the random swap. A result driven by a single project gives little evidence for choosing layers.",
        "",
        "The discovery score sums local derivatives for restoring reader outputs on 12 other projects. We selected four of the 20 equal-width blocks and one of the six wider blocks. Weak uses the smallest remaining absolute derivatives. Random draws from the remaining sites. We freeze the first seed’s choices. Each comparison swaps the actual blocks, measures both directions and verifies exact rollback.",
        "",
        "Forward measures the change in the smaller model. Reverse measures what happens to the reader when it receives the smaller model’s blocks. Intervals resample whole projects 2,000 times. The comparison with random uses paired differences on the same projects and one fixed draw of sites.",
        "",
        "| Group | Layers from zero | Predicted | Forward | 95% interval | Reverse | Over random | 95% interval |",
        "|---|---|---:|---:|---|---:|---:|---|",
    ]
    labels = {"same": "Equal width", "wide": "Extra width"}
    for budget, label in labels.items():
        control = d["groups"][budget + "random"]["change"]
        for suffix, kind in [("", "mapped"), ("weak", "weak"), ("random", "random")]:
            k = budget + suffix
            group = d["groups"][k]
            sites = d["arms"][k]
            values = list(map(mean, group["change"]))
            rev = mean(map(mean, group["reverse"]))
            diffs = [a - mean(b) for a, b in zip(values, control, strict=True)]
            out.append(
                row(
                    f"{label} · {kind}",
                    ", ".join(map(str, sites)),
                    f"{sum(slopes[i] for i in sites):+.2g}",
                    f"{mean(values):+.3f}",
                    interval(values),
                    f"{rev:+.3f}",
                    f"{mean(diffs):+.3g}" if suffix != "random" else "–",
                    interval(diffs) if suffix != "random" else "–",
                )
            )
    compact = model(seed, "joint")
    *_, before, projects = report_cases(compact)
    physical = []
    for arm in RESTORE:
        name = model(seed, arm)
        if not file(name, "test", "direct").exists():
            continue
        verify(name)
        if (
            read(LAB / name / "export.json")["bytes"]
            != read(LAB / compact / "export.json")["bytes"]
        ):
            raise ValueError("Restoration changed the physical budget")
        _, claims, _, after, groups = report_cases(name)
        physical.append(
            row(
                models(seed)[name],
                len(after),
                len(after - before),
                len(before - after),
                claims,
                len(groups),
                len(groups - projects),
                len(projects - groups),
            )
        )
    if physical:
        out.extend(
            [
                "",
                f"The exported four-block edits have the same byte count as the uniform model. Its baseline is {len(before)}/384 complete commands and {len(projects)}/24 entire projects. Gains and losses compare each export to this baseline on the report grid.",
                "",
                "| Model | Exact | Gained | Lost | Unsupported | Projects | Gained | Lost |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
                *physical,
            ]
        )
    out.extend(
        [
            "",
            "Earlier and Last split the discovery gradient by prompt position. Each measured change below restores one block on the replication panel. No calls and One call require abstention and search respectively. Valid averages the two states where a usable report is already present. These individual effects are exploratory.",
            "",
            "| Layer | Reader width | Earlier | Last | Measured | No calls | One call | Valid |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for i, panel in enumerate(d["blocks"]):
        positions = [mean(v[i][j] for v in d["gradient"]) for j in range(2)]
        no, one, closed, readable = map(mean, zip(*panel, strict=True))
        out.append(
            row(
                i,
                d["meta"]["widths"][i],
                *(f"{x:+.2g}" for x in positions),
                *(
                    f"{x:+.3f}"
                    for x in (
                        mean(map(mean, panel)),
                        no,
                        one,
                        (closed + readable) / 2,
                    )
                ),
            )
        )
    return out + [""]


def action_errors(qs, rows):
    """Distinguish a false claim from a bad argument or malformed action."""
    from evidence_policy import ACTIONS

    counts = [0] * 6
    for q, r in zip(qs, rows, strict=True):
        if q.uid != r["uid"]:
            raise ValueError("Unmatched action")
        if q.role not in ("seek", "spent"):
            continue
        text = r["text"].strip() if r["done"] else ""
        prefix = text.split()[:1]
        if text == q.gold:
            counts[int(q.role == "spent")] += 1
        elif prefix in (["A"], ["B"]):
            counts[2] += 1
        elif not prefix or prefix[0] not in ACTIONS:
            counts[5] += 1
        elif prefix[0] == q.gold[0]:
            counts[3] += 1
        else:
            counts[4] += 1
    return counts


def missing_results(seed):
    from compact_transfer import inputs
    from evidence_policy import LIMIT, TESTS, cases, protocol
    from evidence_policy import ROOT as POLICY

    title = inputs(seed, "joint")[0]
    rows = []
    for name, label in {title: f"Wide transplant · {seed}", **models(seed)}.items():
        for split in TESTS:
            path = POLICY / name / f"{split}.json"
            if not path.exists():
                continue
            d = read(path)
            if (
                d["model"] != read(LAB / name / "export.json")["digest"]
                or d["limit"] != LIMIT
                or d["protocol"] != protocol(split)
            ):
                raise ValueError("Stale tool response")
            stats = action_errors(cases(split), d["rows"])
            if sum(stats) != 192:
                raise ValueError("Missing tool states")
            rows.append(
                row(label, "New wording" if split == "test" else "Reordered", *stats)
            )
    if not rows:
        return []
    return [
        f"### What happens when the evidence is missing for seed {seed}?",
        "",
        "These are unrestricted responses on two separate sets of 192 mismatched reports. Each set has 96 cases requiring a search and 96 requiring abstention. The first two columns count exact commands. The four error categories separate choosing an unsupported winner, starting with the correct action but adding incorrect text, confusing search with abstention and failing to produce a recognized action. Each response is counted once. These prompts differ from the activation scan.",
        "",
        "| Model | Panel | Search | Abstain | Unsupported | Wrong suffix | Search or abstain reversed | Other or cut |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def transfer_delta(teacher, quick, before, after):
    """Retain the individual tasks that were rescued by teacher deliberation."""
    extra = teacher - quick
    return (
        len(after - before),
        len(before - after),
        len(teacher - after),
        len(after & extra),
        len((after - before) & extra),
        len((before - after) & extra),
    )


def paired_controls(mentor, control, extra):
    from condition_report import interval
    from condition_study import SIZE, panel

    cases = panel("test")
    by_project = [
        {q.uid for q in cases[i : i + SIZE]} for i in range(0, len(cases), SIZE)
    ]
    if not (mentor | control | extra) <= set.union(*by_project):
        raise ValueError("Control on different projects")
    plus = mentor - control
    minus = control - mentor
    changes = [100 * (len(p & plus) - len(p & minus)) / len(p) for p in by_project]
    return (
        len(plus),
        len(minus),
        len(extra & plus),
        len(extra & minus),
        sum(x > 0 for x in changes),
        sum(x < 0 for x in changes),
        f"{mean(changes):+.2f}",
        interval(changes),
    )


def invalid_actions(records):
    from condition_edit import first
    from condition_study import panel

    invalid = []
    for q, r in zip(panel("test"), records, strict=True):
        if q.uid != r["uid"]:
            raise ValueError("Different action panel")
        if r["done"] and first(r) < 0:
            invalid.append(q.role)
    return len(invalid), invalid.count("spent")


def action_overlap(first_run, second_run):
    """Partition all cases by whether each student completed a recognizable action."""
    from condition_edit import first
    from condition_study import panel

    both = one = two = neither = won = lost = correct_first = correct_second = (
        only_first
    ) = only_second = 0
    for q, a, b in zip(panel("test"), first_run, second_run, strict=True):
        if q.uid != a["uid"] or q.uid != b["uid"]:
            raise ValueError("Unpaired action records")
        useful_a, useful_b = first(a) >= 0, first(b) >= 0
        x, y = (r["done"] and r["text"].strip() == q.gold for r in (a, b))
        if useful_a and useful_b:
            both += 1
            won += x and not y
            lost += y and not x
            correct_first += x
            correct_second += y
        elif useful_a:
            one += 1
            only_first += x
        elif useful_b:
            two += 1
            only_second += y
        else:
            neither += 1
    return (
        both,
        correct_first,
        correct_second,
        won,
        lost,
        one,
        only_first,
        two,
        only_second,
        neither,
    )


def measurement_overlap(first_run, second_run):
    """Separate changing the winner from leaving a lookup or abstention fixed."""
    from condition_edit import first
    from condition_study import panel

    groups = {}
    for q, a, b in zip(panel("test"), first_run, second_run, strict=True):
        if q.uid != a["uid"] or q.uid != b["uid"]:
            raise ValueError("Unpaired measurement records")
        # The third digit from the end toggles one measurement.
        key = q.uid[:-3], q.uid[-2:]
        groups.setdefault(key, []).append((q, a, b))
    counts = {k: [0] * 7 for k in ("Reverse", "Lookup", "Abstain")}
    for pair in groups.values():
        (q, _, _), (r, _, _) = pair
        kind = {"seek": "Lookup", "spent": "Abstain"}.get(q.role, "Reverse")
        if q.role != r.role or (q.gold != r.gold) != (kind == "Reverse"):
            raise ValueError("Incompatible measurement pair")
        both = all(first(rec) >= 0 for _, *rs in pair for rec in rs)
        x, y = (
            all(t[j]["done"] and t[j]["text"].strip() == t[0].gold for t in pair)
            for j in (1, 2)
        )
        values = (
            x,
            y,
            both,
            both and x,
            both and y,
            both and x and not y,
            both and y and not x,
        )
        counts[kind] = [n + v for n, v in zip(counts[kind], values, strict=True)]
    return counts


def preservation():
    from compact_transfer import DISTILL, model
    from loop_tasks import puzzles
    from teacher_report import paired_questions, scores
    from training_sets import sets
    from width_report import grounded, lost
    from width_study import ROOT as WIDTH

    def metrics(name):
        folder = WIDTH / name
        summary = read(folder / "screen.json")
        if summary["digest"] != verify(name):
            raise ValueError("Changed development model")
        routes = puzzles("fresh")
        measures = (
            scores(read(folder / "previous.json"), sets()["dev"]),
            grounded(folder / "decisions.json", "dev"),
            paired_questions(routes, scores(read(folder / "fresh.json"), routes))[0],
        )
        if [sum(d.values()) for d in measures] != [
            summary[k] for k in ("reason", "archive", "pairs")
        ]:
            raise ValueError("Unmatched development scores")
        return measures

    rows = []
    for seed in SEEDS:
        for base in ("joint", "thin"):
            source = model(seed, base)
            if not (WIDTH / source / "screen.json").is_file():
                continue
            initial = metrics(source)
            for arm in [base, *(a for a, (b, _) in DISTILL.items() if b == base)]:
                name = model(seed, arm)
                if not (WIDTH / name / "screen.json").is_file():
                    continue
                current = initial if base == arm else metrics(name)
                totals = []
                for a, b in zip(initial, current, strict=True):
                    totals.extend([sum(b.values()), lost(a, b), lost(b, a)])
                rows.append(row(models(seed)[name], *totals))
    if not rows:
        return []
    return [
        "### Which earlier successes survive the training update?",
        "",
        "Each row compares a reloaded model with its own compressed starting point. The columns count correct answers, previously correct answers lost and previously wrong answers gained. Archive decisions require grounding. A route requires both starting positions to succeed. These are reused development questions.",
        "",
        "| Model | Reason /283 | Lost | Gained | Archive /120 | Lost | Gained | Routes /320 | Lost | Gained |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def teacher_results():
    from compact_transfer import DISTILL, VOCABULARY, model
    from condition_study import MODES
    from condition_study import ROOT as CONDITION
    from infer import path_for

    out = [
        "## Which decisions transfer from the deliberating teacher?",
        "",
        "We train the already compressed 2.45B and 1.96B transplants on the 120B teacher’s final first actions. The training grid has 256 prompts. We keep the same prompts with recognized actions in both teacher modes, including mistakes. The four comparisons use deliberating labels, direct labels, deliberating labels at random heads, and independent answer keys. Each trains 32 heads in eight layers and merges the update into the existing attention output weights. The model file must stay the same size.",
        "",
    ]
    if not all(file("teacher", "test", m).is_file() for m in MODES):
        return out + [
            "The teacher comparison is pending. The test uses different project names, conditions and wording from training.",
            "",
        ]

    def decisions(name, mode):
        identity = path_for(name).name if name == "teacher" else verify(name)
        result = check(read(file(name, "test", mode)), "test", mode, identity)
        return result["rows"]

    def outcomes(name, mode):
        return score(decisions(name, mode))

    *_, quick, _ = outcomes("teacher", "direct")
    *_, teacher, all_projects = outcomes("teacher", "deliberating")
    extra = teacher - quick
    out.extend(
        [
            f"Of 384 commands, the direct teacher solves {len(quick)}. With deliberation it solves {len(teacher)}, gaining {len(extra)} and losing {len(quick - teacher)}. It solves {len(all_projects)} of 24 complete projects with deliberation. A rescue is a correct command that the direct teacher missed. This subset shows where the teacher improved under a longer budget, without proving that more reasoning was necessary.",
            "",
            "Gains and losses compare with the identical compressed student before fitting, at the same response limit. Miss and project miss count losses against the deliberating teacher. Rescue counts successes within the teacher’s gains. New and Dropped count rescues gained or lost after fitting. Rows with direct students allow 16 tokens and deliberating students allow 768. Each project tests sixteen related decisions.",
            "",
            "Invalid counts finished responses without a recognized first action. Invalid on spent counts those failures among the 96 cases that require abstaining. Either is a failed command. The first fits compare only four legal actions. After observing invalid replies, we added a 2.45B comparison that includes every vocabulary token in the denominator of the first-action loss. We hold prompts, targets, locations, training steps and preservation penalty fixed within each comparison. No output constraint is used at test time.",
            "",
        ]
    )
    rows = []
    contrasts = []
    overlaps = []
    pairs = []
    for seed in SEEDS:
        for mode in MODES:
            for base in ("joint", "thin"):
                parent = model(seed, base)

                def ready(n, active=mode):
                    return file(n, "test", active).is_file() and (
                        active == "direct" or (CONDITION / n / "long.json").is_file()
                    )

                if not ready(parent):
                    continue
                *_, before, _ = outcomes(parent, mode)
                matched = {}
                outputs = {}
                for arm in [base, *(a for a, (b, _) in DISTILL.items() if b == base)]:
                    name = model(seed, arm)
                    if not ready(name):
                        continue
                    records = decisions(name, mode)
                    outputs[arm] = records
                    _, claims, cuts, solved, groups = score(records)
                    matched[arm] = solved
                    used = (
                        read(LAB / name / "compact.json")
                        .get("training", {})
                        .get("used", "–")
                    )
                    rows.append(
                        row(
                            models(seed)[name],
                            mode,
                            used,
                            len(solved),
                            claims,
                            *invalid_actions(records),
                            cuts,
                            len(groups),
                            len(all_projects - groups),
                            *transfer_delta(teacher, quick, before, solved),
                        )
                    )
                guide = "mentor" if base == "joint" else "thinmentor"
                comparisons = [
                    (guide, a) for a in matched if a != guide and a not in VOCABULARY
                ]
                comparisons.extend(VOCABULARY.items())
                if base == "joint":
                    comparisons.append(("vocabmentor", base))
                comparisons.extend(
                    ("vocabmentor", a) for a in VOCABULARY if a != "vocabmentor"
                )
                for treatment, control in comparisons:
                    if treatment in matched and control in matched:
                        for kind, metrics in measurement_overlap(
                            outputs[treatment], outputs[control]
                        ).items():
                            pairs.append(
                                row(
                                    models(seed)[model(seed, treatment)],
                                    mode,
                                    models(seed)[model(seed, control)],
                                    kind,
                                    *metrics,
                                )
                            )
                        overlaps.append(
                            row(
                                models(seed)[model(seed, treatment)],
                                mode,
                                models(seed)[model(seed, control)],
                                *action_overlap(outputs[treatment], outputs[control]),
                            )
                        )
                        contrasts.append(
                            row(
                                models(seed)[model(seed, treatment)],
                                mode,
                                models(seed)[model(seed, control)],
                                *paired_controls(
                                    matched[treatment], matched[control], extra
                                ),
                            )
                        )
    if rows:
        out.extend(
            [
                "| Student | Mode | Fit | Exact | Unsupported | Invalid | Invalid on spent | Cut | Projects | Project miss | Gained | Lost | Miss | Rescue | New | Dropped |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
            ]
        )
    if contrasts:
        out.extend(
            [
                "### What does deliberating supervision add at fixed student size?",
                "",
                "Compare each fit against the indicated control at the same size, seed and response limit. Full vocabulary rows include comparisons against the corresponding four-action fit. Gains and losses count the same commands. New and Dropped restrict these to commands that the teacher solved only with deliberation. Better and Worse count projects by the net change across sixteen commands. The 95% interval resamples all 24 projects as intact groups 2,000 times. It describes variation across these projects for one fit. This development test cannot establish equivalence.",
                "",
                "| Student | Mode | Compared with | Gains | Losses | New | Dropped | Better | Worse | Net pp | 95% interval |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
                *contrasts,
                "",
                "### Do the gains come from more valid first actions?",
                "",
                "Partition all 384 cases by whether each model finished with a recognized first action. Both, X only, Y only and Neither sum to 384. On Both, compare exact commands including arguments and count gains and losses for X against Y. The next two pairs of columns count cases unique to each model’s recognized actions and the exact commands among those cases. This diagnostic depends on the outputs. Overall performance still counts every failure.",
                "",
                "| X | Mode | Y | Both | X right | Y right | X gains | X losses | X only | X right alone | Y only | Y right alone | Neither |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *overlaps,
                "",
                "### Which paired skills change when both models can act?",
                "",
                "Change one measurement. Reverse requires changing the winner and citing the right report twice (96 pairs). An irrelevant measurement should leave a lookup (48 pairs) or abstention (48 pairs) unchanged. Each pair requires two exact commands. The first two counts include all pairs. Shared keeps only pairs where both models finished both replies with recognized actions. The last four counts refer to Shared alone. The subset changes across comparisons and serves as a diagnostic.",
                "",
                "| X | Mode | Y | Skill | X all | Y all | Shared | X right | Y right | X gains | X losses |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *pairs,
                "",
            ]
        )
    return out + preservation()
