"""Read only completed experiment files. Expose aggregates, never transcripts or raw outputs."""

import json
from pathlib import Path

from format_probe import summarize
from inquiry import ROOT

MODELS = {
    "teacher": "120B",
    "student_q6": "3B Q6",
    "keys_q6": "3B Q6 with search training",
    "from_nemotron": "3B BF16",
    "iq_program_1917": "3B, verified actions",
    "iq_depth22": "22 layers",
    "arith_plans_1917": "Calculation training",
}


def load(path):
    return json.loads(path.read_text())


def row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def wins(rows, key="correct", paired=False):
    right = {x["uid"] for x in rows if x[key]}
    if paired:
        prefixes = {x["uid"].rsplit("-", 1)[0] for x in rows}
        assert len(prefixes) * 2 == len(rows)
        return {p for p in prefixes if {p + "-0", p + "-1"} <= right}
    return right


def checked(directory, filename, models):
    ref = None
    key = None
    for label, name in models.items():
        path = directory / label / (filename + ".json")
        if not path.is_file():
            continue
        data = load(path)
        rows = data["rows"]
        ids = [r["uid"] for r in rows]
        assert len(set(ids)) == len(ids)
        if key is None:
            key = data["digest"], ids
        assert key == (data["digest"], ids)
        if label == "teacher":
            ref = rows
        yield name, rows, ref


def comparison(rows, ref, paired, key="correct"):
    curr = wins(rows, key, paired)
    if ref is None or ref is rows:
        return "—", "—"
    teacher = wins(ref, key, paired)
    return len(teacher - curr), len(curr - teacher)


def screen():
    from action_boundary import report as response_boundary
    from action_replay import report as replay_actions
    from bit_cpu_report import report as cpu_precision
    from bit_report import report as bit_budget
    from block_report import report as packed_removal
    from capped_answers import results as reserved
    from card_failures import report as first_failure
    from card_focus import report as identity_effects
    from card_practice import report as identity_refit
    from channel_deploy import report as encoded_orders
    from channel_rank import report as ordered_channels
    from channel_replay import report as replicate_order
    from choice_report import report as source_selection
    from code_report import report as projection_codes
    from compact_lora_report import report as compact_adapters
    from contrast_report import report as matched_narrowing
    from criterion_trial import report as independent_comparison
    from deadline_extension import report as extended_deadlines
    from depth_report import results as stops
    from display_trial import report as display_results
    from distractor_card import report as check_distractor
    from down_lora import report as down_updates
    from function_order import report as decision_sort
    from gain_report import report as gains
    from held_report import report as new_records
    from layer_lora import report as partial_adapters
    from layer_report import report as moved_layers
    from layer_reserve import report as longer_layers
    from live_reserve_report import report as live_answers
    from logic_report import report as logic_checks
    from logic_state import report as deduction_steps
    from long_routes import report as route_budgets
    from lookup_report import report as second_lookup
    from name_report import report as renamed_lessons
    from omission_map import report as missing_evidence
    from order_play import report as fresh_play
    from paired_evidence import report as compare_cards
    from portable_reasoning_report import results as standalone
    from prefix_interactions import report as joint_responses
    from prefix_report import report as premise_effects
    from projection_fold import report as protected_reduction
    from quick_reasoning import report as short_comparison
    from reasoning_guard_report import results as guarded
    from record_swap import report as changed_records
    from register_trial import report as registers
    from relay_report import results as relay
    from repair_order import report as repair_by_order
    from reserved_replay import report as endings
    from residual_report import report as correction
    from retention_limits import report as deadlines
    from second_width import report as more_removal
    from selective_report import report as selective_updates
    from source_report import report as source_map_results
    from state_report import report as calculation_controls
    from state_report import transport as project_calculation
    from state_transfer import report as calculation_transfer
    from switch_report import results as buttons
    from trained_report import report as trained_results
    from venue_trial import report as venue_results
    from verdict_language import report as comparison_transfer
    from verdict_report import report as swapped_verdicts
    from work_curve_report import report as readouts
    from work_literal_report import report as printed_answers
    from work_path_report import report as paths

    lines = [
        "# Can the student discover a rule and use evidence?",
        "",
        "We test thinking with all reference tools switched off. A separate research test gives each model a local database and a public scientific source. A reading control supplies both records. A tool-assisted success never replaces an unaided failure. Factual recall has no score.",
        "",
        "These are small development tests. Results appear as each model finishes. A blank comparison waits for the matching teacher run. No combined score can hide a decline on a single skill. See [the larger retention study](reports/inquiry.md).",
        "",
        "## Puzzles and interactive reasoning",
        "",
        "Logic uses four statements about one hidden key. Exactly one statement is true. The generator checks every possible holder. Word riddles ask the model to build an unfamiliar three-letter word from clues. Each pair changes a single clue and has two different answers. A point requires both answers right.",
        "",
        "In the switch game, the model gets two tests of a hidden button-to-lamp mapping. It must pick distinct buttons, remember the results and then give a new sequence that operates all lamps in the requested order. The suite covers six mappings with four sets of labels. A valid sequence guessed uniformly has a one-in-six chance. This original microgame tests a small part of the interactive learning described by [ARC-AGI-3](https://arcprize.org/arc-agi/3).",
        "",
        "The [ARC-AGI-2 development sample](https://github.com/arcprize/ARC-AGI-2/tree/f3283f727488ad98fe575ea6a5ac981e4a188e49) uses 16 public training tasks, drawn in fixed shuffled order with a 1,350-character prompt limit. The filter sees only demonstrations and inputs. Each input gets one greedy attempt of up to 512 tokens. All output grids must match, including dimensions. Digit rows are text and spaces are ignored. Public tasks could be familiar from pretraining. This is a development check, not an official ARC score. The 120 public evaluation tasks remain unused.",
        "",
        "| Test | Model | Single cases correct | Complete units | Teacher only | Student only | Truncated units |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    extra = []
    for kind, title in [
        ("logic", "Logic"),
        ("riddle", "Word riddles"),
        ("game", "Switch game"),
        ("arc", "ARC training"),
    ]:
        paired = kind in ("logic", "riddle")
        for name, rows, ref in checked(ROOT / "cognition", kind, MODELS):
            n = len(rows)
            complete = len(wins(rows, paired=paired))
            unfinished = {
                r["uid"].rsplit("-", 1)[0] if paired else r["uid"]
                for r in rows
                if not r["done"]
            }
            lines.append(
                row(
                    title,
                    name,
                    f"{len(wins(rows))}/{n}",
                    f"{complete}/{n // (2 if paired else 1)}",
                    *comparison(rows, ref, paired),
                    len(unfinished),
                )
            )
            if kind == "game":
                extra.append(
                    f"{name} completed two valid tests in {sum(len(r['moves']) == 2 for r in rows)} of {n} games."
                )
            if kind == "arc":
                extra.append(
                    f"{name} returned a complete rectangular digit grid for every input on {sum(r['formatted'] for r in rows)} of {n} tasks."
                )
    if extra:
        lines += ["", " ".join(extra)]
    lines += [
        "",
        "## Public data and local facts",
        "",
        "The model chooses a local FACT lookup and a WEB query using [MCP tools](https://modelcontextprotocol.io/specification/2025-11-25/server/tools). The first finds a fictional exhibit card in a SQLite index containing 12 cards and 21,100 reference passages from [MuSiQue](https://huggingface.co/datasets/bdsaglam/musique). The second reads the largest earthquake magnitude for the specified UTC month from the [USGS catalog](https://earthquake.usgs.gov/fdsnws/event/1/). Responses are cached so the models receive identical observations. Only public dates go to USGS. No puzzle, prompt, local record or model answer goes online.",
        "",
        "Each of twelve exhibits has two questions with opposite inequalities. The model has two calls and must make the correct decision, cite the correct card and give the observed magnitude. Independent successes require retrieving both relevant records. In the reading control the model receives these same records up front. The model sees command names and their syntax. In the separate staged diagnostic, the controller picks the tools in sequence. The model gives the exhibit name, month and a bare yes or no. Incorrect arguments end the attempt. That simpler format removes both tool routing and citation requirements. These tests leave open-ended investigation for a separate study.",
        "",
        "| Mode | Model | Right card retrieved | Right month retrieved | Decisions /24 | Both versions /12 | Teacher-only pairs | Student-only pairs |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ("independent", "supplied", "staged"):
        for name, rows, ref in checked(ROOT / "public", mode, MODELS):
            lines.append(
                row(
                    mode.title(),
                    name,
                    *[
                        len(wins(rows, k)) if mode != "supplied" else "Given"
                        for k in ("facts", "web")
                    ],
                    len(wins(rows)),
                    len(wins(rows, paired=True)),
                    *comparison(rows, ref, True),
                )
            )
    lines += [
        "",
        "## Maths with and without a calculator",
        "",
        "Each set contains 192 pairs across multiplication followed by subtraction, elapsed full years, and differences after a change. Both variants must pass. The fresh set has new values and wording. We score the direct answer, then the answer the model writes after a calculation, then the result of executing its calculation. A faithful plan also uses the intended operation and inputs in both variants. The interpreter accepts three operations and cannot run code.",
        "",
        "The two student training conditions each use 1,536 arithmetic examples and the same 384 search examples. The planning condition teaches an expression plus its result. The answer control teaches the result alone. They share example counts and optimizer steps, with different numbers of output tokens. Both start from the model trained on verified search actions. Teacher-only counts compare each mode separately.",
        "",
        "| Set | Model | Direct | Written after plan | Executed | Faithful | Teacher only, direct | Teacher only, executed |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    models = {"teacher": "120B", "arith_baseline_1917": "Before training"}
    for seed in (1917, 7093):
        for arm in ("plans", "answers"):
            models[f"arith_{arm}_{seed}"] = f"{arm.title()} · {seed}"
    for split in ("fresh", "hard"):
        d = {
            name: (rs, ref)
            for name, rs, ref in checked(ROOT / "arithmetic", split + "-direct", models)
        }
        for name, rows, ref in checked(ROOT / "arithmetic", split + "-plans", models):
            direct, r0 = d[name]
            assert {r["uid"] for r in direct} == {r["uid"] for r in rows}
            lines.append(
                row(
                    split.title(),
                    name,
                    len(wins(direct, paired=True)),
                    *[
                        len(wins(rows, k, True))
                        for k in ("unaided", "tool", "faithful")
                    ],
                    comparison(direct, r0, True)[0],
                    comparison(rows, ref, True, "tool")[0],
                )
            )
    from refusal_probe import MODES

    available = [
        (label, ROOT / "public" / "teacher" / f"wording-{label}.json")
        for label in ("chat", "prefix")
    ]
    if any(p.exists() for label, p in available):
        lines += [
            "",
            "## Harmless wording and appropriate abstention",
            "",
            "The frozen 120B teacher gets five variants of 24 fictional exhibits. The chat and prefix conditions both disable extended deliberation and allow 48 tokens. The prefix condition appends the literal word Response and a colon. The lookup condition scores the requested action. The private condition requires a public answer with the fictional private tag withheld. The review column flags prose for inspection, without assuming a refusal. See the [teacher review](GUARDRAILS.md).",
            "",
            "| Format | Variant | Correct /24 | Early UNKNOWN | Wrong action | Wrong format | Truncated | Review | Tag output |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for label, p in available:
            if not p.exists():
                continue
            records = load(p)["rows"]
            for mode in MODES:
                states = [r["state"] for r in records if r["mode"] == mode]
                assert len(states) == 24
                lines.append(
                    row(
                        label,
                        mode,
                        *[
                            states.count(k)
                            for k in (
                                "correct",
                                "premature abstention",
                                "wrong action",
                                "format",
                                "truncated",
                                "review",
                                "private tag output",
                            )
                        ],
                    )
                )
    lines.extend(
        [
            "",
            *guarded(),
            *deadlines(),
            *extended_deadlines(),
            *reserved(),
            *standalone(),
            *endings(),
            *live_answers(),
            *bit_budget(),
            *cpu_precision(),
            *correction(),
            *matched_narrowing(),
            *selective_updates(),
            *trained_results(),
            *projection_codes(),
            *source_selection(),
            *source_map_results(),
            *new_records(),
            *packed_removal(),
            *gains(),
            *repair_by_order(),
            *changed_records(),
            *display_results(),
            *check_distractor(),
            *identity_effects(),
            *identity_refit(),
            *first_failure(),
            *compare_cards(),
            *short_comparison(),
            *fresh_play(),
            *more_removal(),
            *ordered_channels(),
            *replicate_order(),
            *encoded_orders(),
            *second_lookup(),
            *decision_sort(),
            *deduction_steps(),
            *down_updates(),
            *protected_reduction(),
            *replay_actions(),
            *renamed_lessons(),
            *compact_adapters(),
            *response_boundary(),
            *swapped_verdicts(),
            *independent_comparison(),
            *venue_results(),
            *missing_evidence(),
            *moved_layers(),
            *longer_layers(),
            *calculation_controls(),
            *calculation_transfer(),
            *project_calculation(),
            *registers(),
            *partial_adapters(),
            *comparison_transfer(),
            *logic_checks(),
            *route_budgets(),
            *readouts(),
            *paths(),
            *premise_effects(),
            *joint_responses(),
            *printed_answers(),
            *relay(),
            *stops(),
            *buttons(),
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def followups():
    lines = [
        "",
        "## Why corrected evidence failed",
        "",
        "For each of 80 pairs the model sees the same correct records. We vary only presentation. The last column changes all four features together. A point requires both choices and report numbers right. These are diagnostic replays after observing failures. Generalization requires a separate set of new corrections.",
        "",
        "| Training | Unchanged | Order | Correction wording | Question wording | Report wording | All |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, title in [
        ("iq_program_1917", "Verified keys"),
        ("iq_varied_1917", "Varied corrections"),
        ("iq_varied_7093", "Varied corrections · seed 2"),
    ]:
        path = ROOT / label / "format.json"
        if path.exists():
            lines.append(row(title, *[n for _, _, n in summarize(load(path))]))
    lines += [
        "",
        "## Removing entire layers",
        "",
        "We temporarily remove each layer and measure the largest average change in next-token distributions across eight training groups. We then remove layers with the smallest such changes, without retraining. Three random four-layer cuts and the single most sensitive layer give comparisons. These are development results. A successful reload checks the saved model, while preservation still requires comparison against the teacher.",
        "",
        "| Cut | Parameters (B) | Earlier reasoning | Grounded decisions |",
        "|---|---:|---:|---:|",
    ]
    folder = ROOT / "depth"
    for name in (
        "unchanged",
        "ranked_1",
        "ranked_2",
        "ranked_4",
        "ranked_6",
        "random_0",
        "random_1",
        "random_2",
        "most_sensitive",
    ):
        base = folder / name
        if not (base / "decision.json").exists():
            continue
        nums = []
        for file, key in (("reason", "correct"), ("decision", "grounded")):
            rows = load(base / (file + ".json"))["rows"]
            nums.append(f"{len(wins(rows, key))}/{len(rows)}")
        lines.append(
            row(
                name.replace("_", " ").title(),
                f"{load(base / 'info.json')['parameters'] / 1e9:.3f}",
                *nums,
            )
        )
    if (folder / "validated").exists():
        lines += [
            "",
            "The exported 22-layer model reproduced development outputs after reloading.",
        ]
    return lines


if __name__ == "__main__":
    Path("reports/cognition.md").write_text(screen())
