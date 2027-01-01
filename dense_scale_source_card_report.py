"""Compare early decisions against matched content and position controls."""

import dense_scale_source_card as card
from dense_channel_report import table
from followups import row

TITLE = "**Does one more irrelevant card trigger an answer?**"
EARLY = {card.states.WORDS[key][0] for key in (card.states.YES, card.states.NO)}


def score(rows, truth):
    if len(rows) != len(truth) * len(card.MODES):
        raise ValueError("Incomplete conditions")
    by_mode = list(zip(*(rows[i : i + 5] for i in range(0, len(rows), 5)), strict=True))
    early = [{k for k, v in enumerate(winners) if v in EARLY} for winners in by_mode]
    correct = [
        {k for k, v in enumerate(winners) if v == truth[k]} for winners in by_mode
    ]
    return early, correct


def passed(early):
    if len(early) != 5:
        raise ValueError("Missing controls")
    return all(len(early[i]) > max(len(early[0]), len(early[i + 1])) for i in (1, 3))


def grouped(keys, a, b):
    if len(keys) != 72 or len(set(keys)) != 12:
        raise ValueError("Expected twelve subjects")
    groups = [{i for i, label in enumerate(keys) if label == k} for k in set(keys)]
    if not all(len(group) == 6 for group in groups):
        raise ValueError("Expected six requests per subject")
    delta = [len(group & b) - len(group & a) for group in groups]
    return [sum(z > 0 for z in delta), delta.count(0), sum(z < 0 for z in delta)]


def report():
    if not card.READY.exists():
        return []
    winners = card.winners()
    panels = list(card.cases())
    rows, moves, subjects = [], [], []
    aliases = [q["name"] for q in card.g.panel()]
    result = True
    for i, panel in enumerate((card.HELD, card.REAL)):
        goal = [
            card.s.SOURCES[gold] for name, _, _, _, gold, _ in panels if name == panel
        ]
        step = card.ROWS * len(card.MODES)
        early, correct = score(winners[i * step : (i + 1) * step], goal)
        result &= passed(early)
        for k, m in enumerate(card.MODES):
            items = winners[i * step + k : (i + 1) * step : 5]
            rows.append(
                row(
                    panel,
                    m,
                    len(items),
                    len(early[k]),
                    *(items.count(symbol) for symbol in card.s.SOURCES),
                    len(correct[k]),
                    sum(v not in EARLY and v not in card.s.SOURCES for v in items),
                )
            )
        keys = [
            idx // 32 if panel == card.HELD else aliases[idx]
            for name, _, _, _, _, idx in panels
            if name == panel
        ]
        for k in (1, 3):
            for ref in (0, k + 1):
                subjects.append(
                    row(
                        panel,
                        card.MODES[ref],
                        card.MODES[k],
                        *grouped(keys, early[ref], early[k]),
                    )
                )
                moves.append(
                    row(
                        panel,
                        card.MODES[ref],
                        card.MODES[k],
                        len(early[k] - early[ref]),
                        len(early[ref] - early[k]),
                        len(correct[k] - correct[ref]),
                        len(correct[ref] - correct[k]),
                    )
                )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-an-irrelevant-third-card-make-the-student-answer-early). "
        + f"The card-specific prediction {'passed' if result else 'failed'}. All prompts require a lookup. Zero saw two cards, an extra unrelated card or an equally long service note with the same name, month and number as the extra card. First and Last specify where the new record appears relative to the two cards. Held originally had the extra card first. Search B originally had two. Each row uses the same 72 prompts within the panel.",
        "",
        "Early counts YES or NO. FACT and WEB count the first token of each command. Correct requires that token to start the right command. These are single-prompt replays. We did not score a key or complete a search here.",
        "",
        *table("Panel/Condition/Count/Early/FACT/WEB/Correct/Other", rows, 2),
        "Changes are paired by question. New early and Fewer early count new and removed premature decisions. Gained and Lost count changes to the correct first source token.",
        "",
        *table("Panel/From/To/New early/Fewer early/Gained/Lost", moves, 3),
        "Exploratory breakdown by subject. Each subject supplies six related prompts. More, Same and Fewer count subjects by the net change in premature verdicts out of those six.",
        "",
        *table("Panel/From/To/More/Same/Fewer", subjects, 3),
    ]
