"""Summarize text replacements on identical prefixes."""

from statistics import mean

import work_literal as trial
from followups import row
from width_study import read


def joint(data):
    """Restrict to examples originally right for both readers with a valid sham."""
    results = []
    for label, panels in [(str(i), [panel]) for i, panel in enumerate(data, 1)] + [
        ("Both", data)
    ]:
        counts = {k: [0] * 4 for k in trial.READERS}
        shared = 0
        for panel in panels:
            for j, (_, matched, _) in enumerate(panel["selected"]):
                responses = {k: panel[k][j]["responses"] for k in trial.READERS}
                if not matched or any(v[0] != "right" for v in responses.values()):
                    continue
                switches = []
                for k, (_, changed, control) in responses.items():
                    condition = 2 * (changed == "mate") + (control == "mate")
                    counts[k][condition] += 1
                    switches.append(condition == 2)
                shared += int(all(switches))
        for k, (neither, sham, changed, both) in counts.items():
            results.append(
                row(
                    label,
                    trial.p.LABELS[k],
                    neither + sham + changed + both,
                    changed,
                    sham,
                    both,
                    neither,
                    shared,
                )
            )
    return results


def report():
    if not trial.DEST.is_file():
        return []
    data = trial.checked(read(trial.DEST))
    lines = []
    for i, panel in enumerate(data, 1):
        for reader in trial.READERS:
            for tag in ("All", "Matched"):
                cases = [
                    r
                    for r, (_, ok, _) in zip(
                        panel[reader], panel["selected"], strict=True
                    )
                    if tag == "All" or ok
                ]
                if not cases:
                    continue
                answers = [r["responses"] for r in cases]
                margins = [r["margins"] for r in cases]
                lines.append(
                    row(
                        trial.p.LABELS[reader],
                        i,
                        tag,
                        len(cases),
                        sum(x == "right" for x, y, z in answers),
                        sum(y == "right" for x, y, z in answers),
                        sum(x == "right" and y == "mate" for x, y, z in answers),
                        sum(x == "right" and z == "mate" for x, y, z in answers)
                        if tag == "Matched"
                        else "–",
                        f"{mean(m[0] - m[1] for m in margins):+.2f}",
                        f"{mean(m[3] for m in margins):+.2f}",
                        f"{mean(m[4] for m in margins):+.2f}",
                    )
                )
    return [
        "### Does a printed answer drive the final decision?",
        "",
        "Each new panel begins with 48 questions. Include only those where the 3.22B model is still working after 384 tokens and the correct number appears in full. Both readers get that same prefix. In the changed version, all complete occurrences of that number become the answer to the paired question. Each reader then supplies its entire answer. Switch counts a previously correct answer that became its counterpart. Matched restricts this comparison to cases where we can alter the same number of other digits instead. Control counts switches for those unrelated changes.",
        "",
        "The last three columns use a separate assisted test. We supply the common leading digits, measure the change in the correct digit’s advantage, then measure the effects of swapping only late or early attention outputs. [See the design](ACTIVATIONS.md#is-the-late-attention-effect-just-reading-a-printed-answer).",
        "",
        "| Reader | Panel | Subset | Cases | Right | Changed right | Switch | Control | Logit shift | Late | Early |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "What happens on the same examples? Restrict to matched cases that both readers answered correctly before editing. The next four columns partition switches to the paired answer. Target only means the answer switched when the number changed and did not switch under the control. Shared counts the same target-only cases in both readers. Neither includes any other wrong answers. This conditional subset cannot estimate autonomous accuracy.",
        "",
        "| Panel | Reader | Both right | Target only | Control only | Both changes | Neither | Shared |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *joint(data),
        "",
    ]
