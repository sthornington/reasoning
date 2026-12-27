"""Attribute the first error of an actual student trajectory on three development sets."""

from collections import Counter

import card_focus as f
import channel_deploy
import display_trial as display
import distractor_card as d
import held_rules
import next_lookup
import second_width
from followups import row
from trained_report import overlap
from width_study import read

e, h, s = f.e, f.h, display.s
FILES = {
    "teacher": "120B teacher",
    f.SOURCE: "Before edit",
    **f.ALL,
    **second_width.FILES,
    **channel_deploy.FILES,
    **next_lookup.FILES,
}
REASONS = (
    "source",
    "key",
    "extra",
    "invalid",
    "cutoff",
    "identifier",
    "value",
    "decision",
    "pass",
)


def reason(q, actions, catalog):
    required = [(kind, e.keys(q)[kind]) for kind in e.NEEDS[q["need"]]]
    for index, (kind, arg, _) in enumerate(actions):
        if kind in ("invalid", "cutoff"):
            return kind
        if index < len(required):
            source, key = required[index]
            if kind != source:
                return "source"
            if arg != key:
                return "key"
        elif kind != "answer":
            return "extra"
        else:
            verdict, card, value = arg.split()
            if card != q["card"]:
                return "identifier"
            if float(value) != catalog[q["month"]]["magnitude"]:
                return "value"
            if verdict != e.target(q, catalog):
                return "decision"
            return "pass"
    raise ValueError("Missing terminal state")


def explain(questions, rows, catalog):
    result = {}
    for q, rec in zip(questions, rows, strict=True):
        if q["uid"] != rec["uid"] or q["uid"] in result:
            raise ValueError("Unpaired histories")
        result[q["uid"]] = reason(q, rec["actions"], catalog)
    return result


def measured(k):
    catalog = read(h.SNAPSHOT)
    panels = {}
    if h.marker(k, d.MODE).exists():
        expected = h.checked(k, d.MODE)
        data = explain(h.questions(), read(h.marker(k, d.MODE))["rows"], catalog)
        if {uid for uid, why in data.items() if why == "pass"} != {
            q["uid"]
            for q, r in zip(h.questions(), expected, strict=True)
            if r["minimal"]
        }:
            raise ValueError("Clean score disagrees")
        panels["Clean"] = data
    if d.marker(k).exists():
        expected = d.checked(k)[0]
        data = explain(d.questions(), read(d.marker(k))["rows"], catalog)
        if {uid for uid, why in data.items() if why == "pass"} != set.union(
            *(x[3] for x in expected.values())
        ):
            raise ValueError("Unrelated score disagrees")
        panels["Extra card"] = data
    if s.marker(k).exists():
        expected = display.verified(k)
        data = {}
        for i, records in enumerate(read(s.marker(k))["rows"]):
            data.update(
                {
                    (i, uid): value
                    for uid, value in explain(s.items(i), records, catalog).items()
                }
            )
        if {key for key, why in data.items() if why == "pass"} != {
            key for key, r in expected.items() if r["minimal"]
        }:
            raise ValueError("Edition score disagrees")
        panels["Changed records"] = data
    return panels


def report():
    if not f.DONE.exists():
        return []
    errors, changes = [], []
    scores = {}
    for k, label in FILES.items():
        scores[k] = {}
        for group, data in measured(k).items():
            counts = Counter(data.values())
            errors.append(
                row(label, group, len(data), *(counts[why] for why in REASONS))
            )
            scores[k][group] = {uid for uid, v in data.items() if v == "pass"}
        if held_rules.marker(k, d.MODE).exists():
            _, starts, maps, _ = held_rules.checked(k, d.MODE)
            scores[k].update({"Rule starts": starts, "Whole maps": maps})
        if k in ("teacher", f.SOURCE):
            continue
        for panel, won in scores[k].items():
            parent = scores[f.SOURCE].get(panel)
            teacher = scores["teacher"].get(panel)
            if parent is None or teacher is None:
                continue
            changes.append(
                row(
                    label,
                    panel,
                    len(won),
                    *overlap(parent, won),
                    *overlap(teacher, won),
                )
            )
    return [
        "## Where did the tool sequence first go wrong?",
        "",
        "Each attempt falls in one column, at its first departure from the required path. Source means the wrong tool or an answer before getting a required record. Key means the right tool with a different exhibit or month. Extra means any tool requested when the evidence was already available. Invalid and Cut count malformed and unfinished replies. For a complete answer we check the identifier, value and verdict in that order. Pass requires all three and exactly the necessary requests. A later correction cannot repair the first error under this measure.",
        "",
        "| Model | Test | Trials | Source | Key | Extra | Invalid | Cut | ID | Value | Verdict | Pass |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *errors,
        "",
        "Rows below compare each edit with the same 2.69B original-order reference before any card edits or further removal, and with the teacher on the same 24-token policy. Compare each skill separately. The direct teacher solves very few rule starts. With a 768-token budget the teacher solves all 48 starts and sixteen maps.",
        "",
        "| Edit | Test | Total | Parent kept | Lost | Added | Teacher kept | Lost | Added |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
    ]
