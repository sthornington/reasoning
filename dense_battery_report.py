"""Keep the identical scoring rule and separate incomplete submissions from decision errors."""

from functools import cache
from types import SimpleNamespace

import dense_battery_cue as cue
import dense_selector_report as selectors
from followups import row

battery, fit = cue.base, cue.fit


def failures(rows, hit):
    bare = timeout = others = 0
    right = set()
    for i, ((text, _, done), case) in enumerate(
        zip(rows, battery.cases(), strict=True)
    ):
        valid = i in hit["valid"]
        parts = text.split()
        if parts and parts[0] == case["gold"]:
            right.add(i)
        if not valid:
            if not done:
                timeout += 1
            elif text.strip() in ("YES", "NO"):
                bare += 1
            else:
                others += 1
    result = [
        bare,
        timeout,
        others,
        len(hit["valid"] - hit["values"]),
        len(hit["values"] - hit["cited"]),
        len(hit["cited"] - hit["solved"]),
        len(hit["solved"]),
    ]
    if sum(result) != len(rows):
        raise ValueError("Inconsistent failure partition")
    return [*result, len(right), len(battery.panel().pairs(right, 1, True))]


def report():
    diagnostic, comparison, lines = [], [], []
    seen = {}
    for tag, study in (("original", battery), ("cue", cue)):
        test = study.stage()
        if not any(test.marker(name).is_file() for name in test.ARMS):
            continue
        evaluate = SimpleNamespace(checked=cache(test.experiment().checked))
        proxy = SimpleNamespace(
            marker=test.marker, ARMS=test.ARMS, experiment=lambda e=evaluate: e
        )
        scorer = fit.cap.parent.isolated(selectors)
        scorer.trial = SimpleNamespace(
            stage=lambda p=proxy: p, t=study.t, TEACHER=study.TEACHER
        )
        pages = scorer.generated()
        if not pages[0].startswith(
            "**Complete independent submissions for the water depth test."
        ):
            raise ValueError("Different generation summary")
        if tag == "original":
            pages[0] = (
                "**Does the frozen adapter transfer to voltage reports?** [Use twelve new devices](ACTIVATIONS.md#does-the-fixed-edit-work-on-a-different-measurement) and score all 384 prompts. Each device provides eight conflicting pairs, eight equal pairs and sixteen changes to the irrelevant value. Count complete replies with both citations in every pair. Charge both orders separately."
            )
        else:
            pages[0] = (
                "**Can the output instruction change the result?** [Change only the submission instruction](ACTIVATIONS.md#can-the-output-instruction-explain-the-missing-citations-on-voltage-reports) and rerun the same devices, dates and values. Retain the original format requirements. This is a diagnostic following a failed transfer."
            )
        pages[2] = pages[2].replace("Depth", "Voltage").replace("Stations", "Devices")
        lines.extend(pages)
        for name in test.ARMS:
            if not test.marker(name).is_file():
                continue
            cfg, data, result = evaluate.checked(name)
            records = data["trials"][study.t.FIRST]["rows"]
            openings = [(text.split() or [""])[0] for text, _, _ in records]
            z = result[study.t.FIRST]
            diagnostic.append(row(tag, name, *failures(records, z)))
            files = (cfg["model"], cfg["adapter"])
            if tag == "original":
                seen[name] = files, openings, z
            else:
                before, words, old = seen[name]
                if files != before:
                    raise ValueError("Different deployment for output instruction")
                changed = sum(a != b for a, b in zip(words, openings, strict=True))
                changes = [
                    v
                    for k in ("valid", "solved", "conflict")
                    for v in (len(z[k] - old[k]), len(old[k] - z[k]))
                ]
                comparison.append(row(name, changed, *changes))
    if diagnostic:
        lines.extend(
            [
                "**What broke on the voltage task?** The first seven counts partition the 384 replies. Bare means only YES or NO. Other covers remaining invalid actions. For a valid reply, count the first error in the order voltage, card, verdict. The final two columns consider only the first word, even for a failed action. Those partial results receive no credit in the main measurements.",
                "",
                "| Instruction | File | Bare | Timeout | Other | Wrong voltage | Wrong card | Wrong verdict | Correct | First right | First conflict pairs /96 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *diagnostic,
                "",
            ]
        )
    if comparison:
        lines.extend(
            [
                "Changes compare the revised submission instruction with the original on each file. Compare exact first words even for invalid replies.",
                "",
                "| File | First word changed | Valid gained | Valid lost | Correct gained | Correct lost | Conflict gained | Conflict lost |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
                *comparison,
                "",
            ]
        )
    return lines
