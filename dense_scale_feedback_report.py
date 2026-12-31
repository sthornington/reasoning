"""Measure exact legal moves and paired lamp orders with and without supplied probes."""

import dense_scale_game_feedback as trial
from dense_channel_report import table
from dense_joint_report import retained
from followups import row

TITLE = "**Can the student infer the lamp order with the two observations supplied?**"


def report():
    if not trial.marker(trial.RESET).is_file():
        return []
    trial.checked(trial.RESET)
    panel = trial.g.panel()
    target = trial.games.score(panel, trial.g.teacher()["games"])
    if len(target[1]) != 24:
        raise ValueError("Missing teacher pairs")
    stats, changed, costs = [], [], []
    scores = {}
    for m in trial.ORDER[:-1]:
        doc = trial.checked(m)
        cfg, _, paths = trial.setup(m)
        trial.z.t.a.verify(cfg, paths)
        for mode in (trial.FREE, trial.GIVEN):
            data = doc[mode]
            out = trial.validate(panel, mode, data)
            scores[m, mode] = out
            individual, pairs, relaxed, both, legal = out
            first = sum(bool(v["moves"]) for v in data["games"])
            probe = (first, len(legal)) if mode == trial.FREE else ("–", "–")
            stats.append(
                row(
                    m,
                    mode,
                    *probe,
                    len(individual),
                    len(pairs),
                    len(relaxed),
                    len(both),
                )
            )
            for prev in ((trial.BASE, mode), (m, trial.FREE)):
                if prev == (m, mode):
                    continue
                for i, unit in enumerate(("game", "pair")):
                    changed.append(
                        row(
                            *prev,
                            m,
                            mode,
                            unit,
                            len(target[i]),
                            *retained(scores[prev][i], out[i], target[i]),
                        )
                    )
            costs.append(
                row(
                    m,
                    mode,
                    cfg["parameters"],
                    cfg["bytes"],
                    f"{sum(doc['buffers'].values()):.2f}",
                    sum(len(v) for _, v in data["calls"]),
                    *trial.games.timing(data),
                )
            )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-a-compact-model-use-game-feedback-if-the-first-moves-are-supplied). The 120B teacher won 48 games and 24 pairs in free play. First and Second count legal moves. Given supplies both observations and excludes the moves from scoring. Loose removes ordinary spaces from the final answer only.",
        "",
        *table("File/Mode/First/Second/Won/Pairs/Loose/Loose pairs", stats, 2),
        "Changes on the same teacher successes. A given answer receives help and is excluded from independent performance.",
        "",
        *table(
            "From/Mode/To/Mode/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            changed,
            5,
        ),
        "Reported buffers, generated responses, tokens and generation time. An illegal move ends play early.",
        "",
        *table("File/Mode/Parameters/Bytes/MiB/Responses/Tokens/Seconds", costs, 2),
    ]
