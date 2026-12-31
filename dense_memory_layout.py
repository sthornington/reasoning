"""Repeat the frozen difference intervention on two layouts with viable openings."""

import sys
from functools import cache
from pathlib import Path

import dense_memory_pair as base
from binding_portable import checksum
from followups import row
from skills_probe import digest
from width_study import read

cap = base.tap.cap
FILES = (cap.GUIDED, cap.PEAK)
START = "**Do the transplanted values change actual verdicts in either 2.63B layout?**"


@cache
def stage(k):
    if k not in FILES:
        raise ValueError("Unknown recipient")
    mod = cap.parent.isolated(base)
    mod.ROOT = base.ROOT / k
    mod.EXE = mod.ROOT / "probe"
    original = mod.checked

    def setup(label):
        sizes = []
        records = []
        paths = []
        for name in (cap.WIDE, k):
            model = cap.stage(name)
            info, files = model.prior.pack.verify(name)
            sizes.append(model.shape(info))
            records.append([info["model"], info["adapter"]])
            paths.extend(files)
        if [s[0] for s in sizes] != [8448, 4864] or (
            base.cases.n.YES,
            base.cases.n.NO,
        ) != (57445, 14089):
            raise ValueError("Changed layout or vocabulary")
        return {
            "program": checksum(Path(__file__)),
            "base": checksum(Path(base.__file__)),
            "code": checksum(base.CPP),
            "exe": checksum(mod.EXE),
            "runtime": cap.stage(k).e.m.p.runtime(),
            "inputs": read(base.cases.READY)["digest"],
            "tasks": digest(list(base.prompts(label))),
            "files": records,
            "base_parameters": [s[1] for s in sizes],
            "panel": label,
            "layout": k,
            "earlier": read(base.marker(label))["digest"],
        }, tuple(paths)

    def checked(label, path=None):
        result = original(label, path)
        donor = base.checked(label)
        if any(a["wide"] != b["wide"] for a, b in zip(result, donor, strict=True)):
            raise ValueError("Changed donor outputs")
        return result

    mod.setup, mod.checked = setup, checked
    return mod


def qualified(stats):
    v = base.compare(stats, "values")
    return (
        v[2] - v[3] >= 12
        and v[4] >= 8
        and v[7] == 0
        and all(v[1] > len(stats[k][0]) for k in ("reverse", "wrong", "keys"))
    )


def summarize(orders, answers):
    x, y = orders
    paired = [{k: base.effects(m, answers) for k, m in v.items()} for v in orders]
    robust = {
        k: tuple(a & b for a, b in zip(paired[0][k], paired[1][k], strict=True))
        for k in base.RULES
    }
    eligible = all(qualified(r) for r in [*paired, robust])

    def opens(k):
        return {
            i
            for i, (a, b) in enumerate(zip(x[k], y[k], strict=True))
            if a[0] in (base.cases.n.YES, base.cases.n.NO)
            and b[0] in (base.cases.n.YES, base.cases.n.NO)
        }

    return {
        k: [
            len(opens(k)),
            len(opens("standard") - opens(k)),
            *base.compare(robust, k),
            len(paired[0][k][0]),
            len(paired[1][k][0]),
            ("yes" if eligible else "no") if k == "values" else "—",
        ]
        for k in base.RULES
    }


def report():
    rows = []
    for label in base.PANELS[1:]:
        for k in FILES:
            m = stage(k)
            if not m.marker(label).is_file():
                continue
            gold = [v for _, v in base.cases.checked()]
            answers = [gold[j] for i in base.selected(label) for j in (i, i + 1)]
            summary = summarize(m.checked(label), answers)
            rows.extend(row(label, k, q, *stats) for q, stats in summary.items())
    if not rows:
        return []
    return [
        START
        + " [Repeat on files that can already answer](ACTIVATIONS.md#does-the-same-transfer-reach-a-model-that-can-start-a-reply). Open counts actual YES or NO openings in both batch orders. Lost open compares with each unmodified recipient. Direction counts correctly ranked pairs using the score difference. Conflict and Equal count pairs with both opening tokens correct in both orders. Up counts improved stations. A and B show conflict counts by batch order. Values must pass in each order and on the intersection.",
        "",
        "| Set | Layout | Source | Open | Lost open | Direction | Conflict | Gained | Lost | Up | Equal | Gained | Lost | A | B | Pass |",
        "|---|---|---|" + "---:|" * 12 + "---|",
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    for j, label in enumerate(base.PANELS):
        for k in FILES:
            m = stage(k)
            needs = [base.marker(label), cap.stage(k).marker(k)]
            if j:
                needs.append(m.marker(base.PANELS[j - 1]))
            yield Work(
                "memory-layout-" + k + "-" + label,
                m.marker(label),
                (*cap.d.CMD[:-1], "dense_memory_layout.py", k, label),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage(sys.argv[1]).run(sys.argv[2])
