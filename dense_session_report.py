"""Published comparisons for capability-controlled inference in one process."""

import dense_session_switch as s
from followups import row
from width_study import read


def response_changes(reference, trial):
    """Count gains and losses on identical questions, independent of the games."""

    def questions(doc):
        calls = (entry for _, items in doc["calls"] for entry in items)
        seen = set()
        for item in doc["rows"]:
            n, state = next(calls, (None, None))
            uid = item["uid"]
            if (
                uid in seen
                or n != item["length"]
                or state not in {"early", "closed", "limit"}
            ):
                raise ValueError("Unmatched question or generation")
            seen.add(uid)
            yield item, state

    counts = {}
    for (a, first), (b, last) in zip(
        questions(reference), questions(trial), strict=True
    ):
        if a["uid"] != b["uid"] or a["domain"] != b["domain"]:
            raise ValueError("Changed question order")
        for key in [(first, last), ("All", "All")]:
            values = counts.setdefault(key, [0] * 7)
            for i, change in enumerate(
                (
                    1,
                    a["correct"],
                    b["correct"],
                    b["correct"] and not a["correct"],
                    a["correct"] and not b["correct"],
                    a["pred"] != b["pred"],
                    a["length"] != b["length"],
                )
            ):
                values[i] += int(change)
    return counts


def changes(label, reference, trial):
    return [
        row(label, *states, *values)
        for states, values in sorted(response_changes(reference, trial).items())
    ]


def report(teachers):
    if not any(s.marker(k).exists() for k in s.ORDER):
        return []
    panel = s.h.dataset()
    tools = teachers()[1]
    ref = s.h.checked(s.h.TEACHER, panel)
    expected = {"before " + g: tools[g] for g in ("search", "reading")}
    expected.update({k: ref[k] for k in ("unaided", *s.h.UNAIDED, "evidence", "games")})
    expected.update({"after " + g: tools[g] for g in ("search", "reading")})
    rows = []
    costs = []
    transitions = []
    comparisons = []
    for k in s.ORDER:
        dest = s.marker(k)
        if not dest.exists():
            continue
        found, matches = s.checked(k, panel=panel)
        for task, gold in expected.items():
            ids = found[task]
            rows.append(
                row(k, task, len(ids), len(gold), len(gold - ids), len(ids - gold))
            )
        data = read(dest)["data"]
        model, adapter, _, plain = s.references(k)
        original = read(plain)
        if k == s.p.BASE:
            baseline = s.rollback.checked(panel)
            active = read(s.v.marker(k, s.v.THINK))
            transitions.extend(changes("parent active", original, active))
        else:
            baseline = s.i.checked(s.i.key(k, s.i.REOPEN), s.v.THINK, inputs=panel)
        transitions.extend(changes(k + " switched", original, data["reason"]))
        for task in ("unaided", *s.h.UNAIDED, "evidence", "games"):
            a, b = baseline[task], found[task]
            comparisons.append(row(k, task, len(a), len(b), len(b - a), len(a - b)))
        seconds = sum(sec for sec, _ in data["reason"]["calls"]) + sum(
            data[phase][label]["seconds"]
            for phase in ("before", "after")
            for label in s.TOOLS
        )
        params = (
            s.c.d.PARAMS + s.p.PARENT_ADAPTER
            if k == s.p.BASE
            else s.p.PARAMS + s.f.COUNT + s.active.shared.EXTRA
        )
        costs.append(
            row(
                k,
                *("yes" if m else "no" for m in matches),
                f"{params:,}",
                f"{model.stat().st_size + adapter.stat().st_size:,}",
                f"{sum(data['reason']['buffers'].values()):,.2f}",
                f"{seconds:,.2f}",
            )
        )
    return [
        "### Can the same running model preserve both modes?",
        "",
        "The [session test](ACTIVATIONS.md#can-one-loaded-deployment-reproduce-the-separate-modes) keeps one model and adapter loaded. The application requests the adapter for clients with both tools, including reading controls. It requests scale zero for clients without tools. The server confirms the scale on each generation. This requires separate tool-enabled and tool-free sessions.",
        "",
        "Before and After each cover the same 192 independent searches and 48 readings. The student has 24 tokens per action and the teacher up to 768. Between the passes both have 768 tokens per turn on 96 unaided pairs, 16 supplied evidence pairs and 24 games. Missed and Extra refer to the 120B teacher.",
        "",
        "| File | Task | Solved | Teacher | Missed | Extra |",
        "|---|---|" + "---:|" * 4,
        *rows,
        "",
        "The three replay columns compare the reasoning and game records with the no-adapter launch and both catalog passes with the corresponding active launch. Buffers are allocations. Seconds sum generation time across all three phases.",
        "",
        "| File | Reason exact | Before exact | After exact | Parameters | Bytes | Buffers MiB | Seconds |",
        "|---|---|---|---|" + "---:|" * 4,
        *costs,
        "",
        "### Which answers changed after switching?",
        "",
        "Compare the standalone run without an adapter with the same model at scale zero after the first catalog pass. Gained and Lost count pairs or games that changed success. Unaided includes the six skills below it.",
        "",
        "| File | Task | Standalone | Switched | Gained | Lost |",
        "|---|---|" + "---:|" * 4,
        *comparisons,
        "",
        "The next table counts individual questions, including supplied evidence, excluding games. Each comparison starts with the standalone run. Active leaves the adapter on. Switched sets its scale to zero. Closed means the model ended its own work. Limit means the controller closed it at 741 tokens. Early means generation stopped before a closing marker. The last two columns count changed answer strings and changed lengths. These groups are determined by the responses, so differences cannot establish the effect of imposing a longer working time.",
        "",
        "| Comparison | Start | End | Questions | Correct before | Correct after | Gained | Lost | Answer changed | Length changed |",
        "|---|---|---|" + "---:|" * 7,
        *transitions,
        "",
    ]
