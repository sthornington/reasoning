"""Separate transport of an edit, behavior, and compute costs in native and reconstructed files."""

import dense_reasoning_actions as actions
import dense_reasoning_group as grouping
import dense_reasoning_lattice_eval as e
import dense_reasoning_matrix_repeat as repeat
import dense_reasoning_transport as transfer
import dense_three_action_exit_report as prior
from dense_channel_report import table
from followups import row

b, test, pack = e.b, e.test, e.pack
ANCHOR = "can-an-activation-guided-edit-survive-the-gguf-file"
MATRIX = "does-the-teacher-allocation-repeat-on-separate-problems"


def milestones():
    yield pack.DONE
    for job in (*e.jobs(), *repeat.jobs(), *transfer.jobs()):
        yield job.marker


def available(panel):
    for name in repeat.ARMS:
        unit = repeat.initial(name) if panel == test.INITIAL else repeat.study(panel)
        if unit.marker(name, b.DIRECT).exists():
            yield name, unit
    for key in grouping.ARMS:
        unit = grouping.study(panel)
        if unit.marker(key, b.DIRECT).exists():
            yield "axis " + key, unit


def comparisons(assessment, native, adapted=False, *, decisions=None, parent=None):
    totals, detail, costs, parsed, games, effects = [], [], [], [], [], []
    for panel in test.PANELS:
        if decisions is not None:
            deployed = decisions.runtime()
            completed = [
                (k, deployed)
                for k in decisions.ARMS
                if deployed.marker(k, panel).exists()
            ]
            if not completed:
                continue
            keys = [(e.BASE, e), (pack.GUIDED, e), *completed]
            if parent is not None:
                keys.insert(2, parent)
            focus = decisions.ARMS[0]
            refs = tuple(k for k, _ in keys if k != focus)
        elif adapted:
            deployed = transfer.runtime()
            completed = [
                (k, deployed)
                for k in transfer.ARMS
                if deployed.marker(k, panel).exists()
            ]
            if not completed:
                continue
            keys = [(e.BASE, e), (pack.GUIDED, e), *completed]
            refs = (e.BASE, pack.GUIDED, transfer.NATIVE, transfer.SHAM)
            focus = transfer.PAIRED
        elif native:
            keys = [(k, e) for k in e.ARMS if e.marker(k, panel).exists()]
            if not keys:
                continue
            refs = (
                e.BASE,
                pack.NEAREST,
                pack.FULL,
                pack.SIGNS,
                pack.SHUFFLE,
                pack.RANDOM,
                pack.CONTENT,
            )
            focus = pack.GUIDED
        else:
            files = list(available(panel))
            if not files:
                continue
            keys = [("original", None), *files]
            refs = ("original", repeat.d.FLAT, repeat.d.SELF, *repeat.CONTROLS)
            focus = repeat.d.TEACHER
        sample = test.cohort(panel)
        cases = {s: sample.panel(s) for s in b.FORMS}
        teacher = {s: sample.reference(s).checked(b.LONG) for s in b.FORMS}

        def success(values, parse, prompts=cases):
            if parse:
                values = {s: actions.replay(prompts[s], values[s]) for s in b.FORMS}
            return prior.outcomes(values, b.FORMS, b.q.N)[1]

        reference = {v: success(teacher, v) for v in (False, True)}
        groups = {}
        for key, unit in keys:
            if native:
                meta = unit.checked(key, panel)
                values = {s: unit.trial(key, panel, s).checked(e.MODE) for s in b.FORMS}
                costs.append(
                    row(
                        panel,
                        key,
                        pack.s.TEXT,
                        meta["bytes"],
                        meta["peak"],
                        *(
                            meta["buffers"].get(k, "unreported")
                            for k in ("model", "KV", "compute")
                        ),
                        f"{meta['startup']:.2f}",
                        sum(len(v[2]) for v in values.values()),
                    )
                )
            elif unit is None:
                values = {s: test.original(panel, s) for s in b.FORMS}
            else:
                label = key.removeprefix("axis ")
                meta = unit.validated(label, b.DIRECT)
                values = {s: unit.stage(label, s).checked(b.DIRECT) for s in b.FORMS}
                costs.append(
                    row(
                        panel,
                        key,
                        meta["parameters"],
                        meta["weights"],
                        meta["package"],
                        meta["peak"],
                        f"{meta['load']:.1f}",
                        sum(len(v[2]) for v in values.values()),
                    )
                )
            total, skills, _ = assessment(
                panel + " " + key, b.FORMS, sample.panel, values, teacher
            )
            totals.append(total)
            detail.extend(skills)
            extra, summary = actions.assess(panel, key, sample, values, teacher)
            parsed.append(summary)
            games.extend(extra)
            for parse, goal in reference.items():
                groups[key, parse] = success(values, parse) & goal
        for parse in reference:
            if (focus, parse) not in groups:
                continue
            for key in refs:
                if (key, parse) in groups:
                    effects.append(
                        row(
                            panel,
                            "parsed" if parse else "strict",
                            key,
                            *prior.difference(
                                groups[key, parse], groups[focus, parse], b.q.N
                            ),
                        )
                    )
    if not totals:
        return []
    if native:
        text = "The GPU server loads only the assembled student file. Server peak counts resident bytes. CUDA buffer sizes are reported by llama.cpp in MiB. They can overlap resident memory on this machine. Startup excludes file assembly and tokenizer checks. Generation time includes local requests and decoding."
        head = "Panel/File/Parameters/File bytes/Server peak bytes/CUDA model/CUDA KV/CUDA compute/Startup seconds/Follow-ups"
    else:
        text = "The teacher allocation uses the 120B replies to choose precision. Axis rows use four-bit grouping across inputs. All files expand to BF16 on load. Repeat rows require the initial file digest and size to match."
        head = "Panel/File/Parameters/Weight bytes/Package bytes/Peak CUDA bytes/Load seconds/Follow-ups"
    return [
        text,
        "",
        *table(head, costs, 2),
        *table(
            "Panel and model/Forms/Calls/Tokens/Limit/Seconds/Right/Teacher right/Kept/Lost/Pairs/Teacher pairs/Kept/Lost",
            totals,
            1,
        ),
        f"Compare {focus} to each reference under the same interface. Strict scoring is primary. Parsed scores use the closed game and lookup rule on the final turn only. Intervals are descriptive paired resamples of problem indices.",
        "",
        *table("Panel/Interface/Reference/Both/Gained/Lost/Net/Low/High", effects, 3),
        *table(
            "Panel/Model/Forms/Strict pairs/Parsed pairs/Strict teacher/Parsed teacher/Strict kept/Parsed kept/Parsed lost",
            parsed,
            2,
        ),
        *table(
            "Panel/Model/Forms/Skill/Earned/Changed/Correct changes/Wrong changes/Strict right/Parsed right/Strict pairs/Parsed pairs/Parsed teacher/Kept",
            games,
            4,
        ),
        *table(
            "Panel and model/Forms/Skill/Teacher pairs/Kept/Wrong move/Wrong answer/Limit/Other format",
            detail,
            3,
        ),
    ]


def report(assessment):
    lines = []
    if repeat.m.study().marker(repeat.d.TEACHER, b.DIRECT).exists():
        lines.extend(
            [
                f"**Does the teacher allocation repeat on separate problems?** [Protocol](ACTIVATIONS.md#{MATRIX}).",
                "",
                f'<a id="{MATRIX}"></a>',
                "",
                *comparisons(assessment, False),
            ]
        )
    if not pack.DONE.exists():
        return lines
    data = pack.checked()
    summary = []
    for key in pack.ARMS:
        result = data["edits"][key]
        summary.append(
            row(
                key,
                result["moved"],
                result["outside"],
                f"{result['norm']:.5f}",
                *(f"{v:.5f}" for v in result["error"]),
            )
        )
    return [
        *lines,
        f"**Can an activation-guided edit survive the GGUF file?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Moved counts changed coefficients within the chosen columns. Outside counts all other changes in the projection. Norm measures the total change in decoded weights. Error is the norm of the difference from the intended BF16 edit's output divided by the norm of that intended output on fixed inputs. Only the 744 training steps informed the integer fit. Each check uses 48 original student activations.",
        "",
        *table(
            "Method/Moved/Outside/Norm/Training error/Check one/Check two", summary, 1
        ),
        *comparisons(assessment, True),
    ]


def training_report(assessment):
    anchor = "can-the-edit-compensate-for-different-inputs"
    if not transfer.DONE.exists():
        return []
    doc = transfer.checked()
    data = []
    for key in transfer.ARMS:
        entry = doc["edits"][key]
        data.append(
            row(
                key,
                entry["moved"],
                f"{entry['correction']:.5f}",
                f"{entry['norm']:.5f}",
                *(f"{v:.5f}" for v in entry["error"]),
            )
        )
    return [
        f"**Can the edit compensate for different inputs?** [Protocol](ACTIVATIONS.md#{anchor}).",
        "",
        f'<a id="{anchor}"></a>',
        "",
        "Use the compressed model's inputs at 744 training steps to approximate the intended BF16 change. Paired fits a correction to the matching input difference. Native uses only the compressed inputs for rounding. Mismatch scrambles the input differences and matches the size of the fitted correction. Only the 576 selected columns can change. The table compares the decoded change on actual GGUF inputs to the intended change on the original BF16 inputs. All error values are relative norms. These projection estimates exclude arithmetic rounding inside the runtime.",
        "",
        *table(
            "Fit/Changed weights/Correction norm/Decoded edit norm/Training error/Check one/Check two",
            data,
            1,
        ),
        *comparisons(assessment, True, True),
    ]
