"""Separate per-layer signs from paired and end-to-end performance."""

import rule_card_pull_report as previous
import rule_card_sites as s
from followups import row


def layers(data):
    which = dict(data["chosen"])
    for i in s.p.SITES:
        stages = [data["scans"][k] for k in s.PROBES]
        effects = [s.effect(probe["sites"][str(i)]) for probe in stages]
        check = stages[-1]
        mute = check["sites"][str(i)]["mute"]
        base = check["base"]
        lost = s.e.hits(base) - s.e.hits(mute)
        gain = s.e.hits(mute) - s.e.hits(base)
        yield row(
            i,
            which.get(i, "—"),
            *(f"{x:+.4f}" for x in effects),
            f"{s.margin(mute) - s.margin(base):+.4f}",
            len(gain & s.TARGET),
            sum(j % 2 == 0 for j in lost),
            len(lost),
        )


def opening(name, key, base, rows):
    improved = sum(rows[i][1] > base[i][1] for i in s.TARGET)
    return row(
        name, key, *previous.counts(base, rows), improved, f"{s.margin(rows):+.4f}"
    )


def report():
    if not s.DONE.exists():
        return []
    data = s.records()
    before = data["before"]
    study = data["files"][s.ARMS[0]]
    steps = []
    for name, v in data["files"].items():
        for i, _ in data["chosen"]:
            steps.append(
                row(name, i, v["signs"][str(i)], f"{100 * v['steps'][str(i)]:.4f}%")
            )
    rows = [opening("Original", key, before[key], before[key]) for key in before]
    for gain in s.GAINS:
        rows.append(
            opening(f"Gain {gain}", "Rank", before["Rank"], data["screen"][str(gain)])
        )
    for name, v in data["files"].items():
        for k, obs in v["weight"].items():
            rows.append(opening(name, k, before[k], obs))
    return [
        "### Which layers changed the preferred tool?",
        "",
        f"The [site test](ACTIVATIONS.md#which-adapter-layers-resist-a-redundant-lookup) measured the same coefficient shift at one layer at a time. The four strongest absolute effects on Select determined the layers and signs. The gain chosen on Rank was {data['gain']}. All exports have {study['parameters']:,} parameters and occupy {study['bytes']:,} bytes with the adapter. Reload and rollback checks passed.",
        "",
        "Each effect is half the difference in mean target margin between adding the paired change and subtracting it. Positive favors the change toward the clean prompt. Mute instead removes the local adapter at the opening position. Its last four columns use Check and compare with the unmodified file. The target is the archive opening with a card and an unrelated measurement. Lost database counts failures among previously correct database openings.",
        "",
        "| Site | Sign | Select | Rank | Check | Mute margin change | Mute target gains | Mute lost database | Mute lost total |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *layers(data),
        "",
        "These are first-token results from complete prompt passes. Each display covers twelve decisions. Gained counts new target openings. Lost elsewhere counts previously correct openings lost across the other three displays. All requires the right opening on all four displays. Margin averages the difference between the target logit and its strongest competitor. Improved counts target margins strictly higher than in the original. Check and the three other test wordings share topics.",
        "",
        "| File | Wording | Missing | Card | Missing with distractor | Card with distractor | Gained | Lost elsewhere | All /12 | Improved /12 | Margin |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The step is the norm of the rounded input factor change as a fraction of the original factor norm. The output factors and the packed base stayed fixed.",
        "",
        "| File | Layer | Sign | Step |",
        "|---|---:|---:|---:|",
        *steps,
        "",
    ]
