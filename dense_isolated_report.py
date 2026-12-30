"""Account for tool specialization, response length, and the cost of the isolated edit."""

from statistics import median

import dense_contrast_trial as active
import dense_isolated_trial as i
from followups import row
from width_study import read

v, h, t, p, f = i.v, i.h, i.t, i.p, i.f


def lengths(doc):
    z = [r["length"] for r in doc["rows"]]
    if len(z) != 224 or not all(isinstance(x, int) and 0 <= x <= 768 for x in z):
        raise ValueError("Invalid response lengths")
    return [
        sum(r["correct"] for r in doc["rows"]),
        sum(r["done"] for r in doc["rows"]),
        median(z),
        sum(x <= 24 for x in z),
        sum(x >= 741 for x in z),
        sum(z),
    ]


def length_report():
    if not v.marker(p.BASE, v.THINK).exists():
        return []
    panel = h.dataset()
    v.checked(p.BASE, v.THINK, inputs=panel)
    h.checked(i.c.PARENT, panel)
    h.checked(h.TEACHER, panel)
    docs = [
        ("120B teacher", h.marker(h.TEACHER)),
        ("Wider off", h.marker(i.c.PARENT)),
        ("Wider on", v.marker(p.BASE, v.THINK)),
    ]
    rows = [row(k, *lengths(read(file))) for k, file in docs]
    return [
        "### Did the active adapter change how long the student worked?",
        "",
        "The same 224 individual questions include supplied evidence and exclude interactive games. Length counts the entire response, including any intermediate work. Both students had 768 tokens and reserved room for the final answer after 741 tokens. The teacher used its own response procedure with the same total allowance. Short and Long count responses of at most 24 and at least 741 tokens, respectively. A shorter response can be a consequence of a changed answer strategy.",
        "",
        "| File | Correct /224 | Finished | Median tokens | Short | Long | Total tokens |",
        "|---|" + "---:|" * 6,
        *rows,
        "",
    ]


def variants(k, mode, panel):
    for arm in i.ORDER:
        file = i.marker(k, arm, mode)
        if not file.exists():
            break
        yield arm, file, i.checked(i.key(k, arm), mode, inputs=panel)
    if not i.marker(k, i.BARE, mode).exists():
        return
    for study, arm in [(active.u, f.LIVE), (active.transfer, active.shared.SHARED)]:
        file = study.marker(k, arm, mode)
        if file.exists():
            yield arm, file, study.checked(study.key(k, arm), mode, inputs=panel)


def deployment(mode, teachers):
    if not any(i.marker(k, i.BARE, mode).exists() for k in f.LAYOUTS):
        return []
    tools = mode == v.TOOLS
    panel = None if tools else h.dataset()
    wide = v.checked(p.BASE, mode) if tools else h.checked(i.c.PARENT, panel)
    teacher = teachers()[1] if tools else h.checked(h.TEACHER, panel)
    tasks = (
        ("search", "reading") if tools else ("unaided", *h.UNAIDED, "evidence", "games")
    )
    rows = []
    costs = []
    for k in f.LAYOUTS:
        for arm, file, out in variants(k, mode, panel):
            if arm == i.BARE:
                base = out
            for task in tasks:
                x, b, y, w = out[task], base[task], teacher[task], wide[task]
                rows.append(
                    row(
                        k,
                        arm,
                        task,
                        len(x),
                        len(x - b),
                        len(b - x),
                        len(w),
                        len(w - x),
                        len(y),
                        len(y - x),
                        len(x - y),
                    )
                )
            doc = read(file)
            data = doc["data"] if tools else doc
            fields = {
                i.BARE: (0, 0),
                i.REOPEN: (0, 0),
                i.ONLY: (active.shared.EXTRA, i.edit.records()["bytes"]),
                f.LIVE: (f.COUNT, f.path(k, f.LIVE).stat().st_size),
                active.shared.SHARED: (
                    f.COUNT + active.shared.EXTRA,
                    active.shared.adapter(k, active.shared.SHARED).stat().st_size,
                ),
            }
            params, size = fields[arm]
            seconds = (
                sum(data[g]["seconds"] for g in ("first", "second"))
                if tools
                else sum(a for a, _ in data["calls"])
            )
            costs.append(
                row(
                    k,
                    arm,
                    f"{p.PARAMS + params:,}",
                    f"{p.SIZE + size:,}",
                    f"{sum(data['buffers'].values()):,.2f}",
                    f"{seconds:.2f}",
                )
            )
    return [
        "### Can the four new directions support search alone?"
        if tools
        else "### Can the isolated correction preserve unaided reasoning?",
        "",
        "Bare has no adapter. Only uses the four additional layer 20 directions. Live uses the recalibrated search adapter. Shared combines them. Reopen reloads the bare model after Only and must match all its actions. Gained and Lost compare with Bare. Missed counts each reference’s successes absent from the file. Extra compares with the teacher.",
        "",
        "The wider reference uses its search adapter. Students get 24 tokens per action and the 120B teacher gets 768. There are 192 searches and 48 readings."
        if tools
        else "The wider reference has its search adapter disabled. Each model gets 768 tokens per turn. The 96 unaided pairs and 16 supplied evidence pairs require both answers. There are 24 interactive games.",
        "",
        "| Cut | Fit | Task | Correct | Gained | Lost | Wider | Missed wider | Teacher | Missed teacher | Extra |",
        "|---|---|---|" + "---:|" * 8,
        *rows,
        "",
        "File costs include all deployed factors. Buffers are allocations. Seconds sum generation calls over one evaluation.",
        "",
        "| Cut | Fit | Parameters | Bytes | Buffers MiB | Seconds |",
        "|---|---|" + "---:|" * 4,
        *costs,
        "",
    ]


def report(teachers):
    return [
        *length_report(),
        *deployment(v.TOOLS, teachers),
        *deployment(v.THINK, teachers),
    ]
