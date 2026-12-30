"""Published comparisons for capability-controlled inference in one process."""

import dense_session_switch as s
from followups import row
from width_study import read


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
        model, adapter, _, _ = s.references(k)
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
    ]
