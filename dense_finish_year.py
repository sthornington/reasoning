"""Transfer the frozen static edits to a separate catalog under two wordings."""

import sys
from pathlib import Path

import dense_quiet_trial as q
import dense_repair_year as y
from binding_portable import checksum
from followups import row
from width_study import read

t, s, a, c = y.t, y.season, q.a, q.a.c
ROOT = q.fit.ROOT / "annual"
START = "original"
ORDER = (q.fit.q.DUAL, q.fit.q.ACTIVE, q.st.RESET)


def key(k, arm):
    if k not in a.LAYOUTS or arm not in ORDER:
        raise ValueError("Unknown file")
    return k + "/" + arm


def marker(k, arm):
    if arm == START:
        a.sizes(k)
        return (
            t.marker(y.PARENT, y.MODE) if k == a.WIDE else y.marker(k, y.edits.SHARED)
        )
    return ROOT / (key(k, arm).replace("/", "-") + ".json")


def prior(k):
    if k == a.WIDE:
        return t.checked(y.PARENT, y.MODE)
    return y.checked(y.key(k, y.edits.SHARED), y.MODE)


def config(name, mode):
    k, arm = name.split("/")
    key(k, arm)
    if mode != y.MODE:
        raise ValueError("Wrong panel")
    start = marker(k, START)
    direct = q.study.marker(k, arm, q.v.TOOLS)
    src = q.study.config(name, q.v.TOOLS)
    t.groups(read(direct), src)
    cfg = t.config(y.PARENT, mode)
    before = read(start)["config"]
    if (
        cfg["budget"] != 24
        or any(cfg[j] != before[j] for j in ("mode", "panel", "budget", "runtime"))
        or src["model"] != before["model"]
        or before["adapter"] != q.fit.config(k)["starting"]
    ):
        raise ValueError("Changed comparison")
    return {
        **cfg,
        "driver": checksum(Path(__file__)),
        "role": "finish-year-" + k + "-" + arm,
        "model": src["model"],
        "adapter": src["adapter"],
        "tool_run": read(direct)["digest"],
        "baseline": read(start)["digest"],
        "references": [read(s.marker(j))["digest"] for j in s.TEACHERS],
    }


def checked(name, mode, file=None):
    k, arm = name.split("/")
    doc = read(file or marker(k, arm))
    result = t.groups(doc, config(name, mode))
    if arm == q.st.RESET and (
        result != prior(k)
        or t.replay(doc, "direct") != t.replay(read(marker(k, START)), "direct")
    ):
        raise ValueError("Reopening changed behavior")
    return result


def run(k, arm):
    dest, name = marker(k, arm), key(k, arm)
    if dest.exists():
        return checked(name, y.MODE)
    prior(k)
    for ref in s.TEACHERS:
        s.checked(ref)
    cfg = config(name, y.MODE)
    adapter = q.adapter(k, arm)
    if checksum(adapter) != cfg["adapter"]:
        raise ValueError("Changed adapter")
    t.evaluate(name, y.MODE, a.p.paths(k)[0], dest, adapter, config, checked)


def jobs():
    from campaign import Work

    for k in a.LAYOUTS:
        before = marker(k, START)
        for arm in ORDER:
            dest = marker(k, arm)
            yield Work(
                "finish-year-" + k + "-" + arm,
                dest,
                (*c.d.job().command[:-2], "dense_finish_year.py", k, arm),
                (
                    before,
                    q.study.marker(k, arm, q.v.TOOLS),
                    q.study.marker(k, q.st.RESET, q.v.TOOLS),
                    *(s.marker(j) for j in s.TEACHERS),
                ),
            )
            before = dest


def report():
    if not any(marker(k, ORDER[0]).exists() for k in a.LAYOUTS):
        return []
    refs = {}
    for role in s.TEACHERS:
        raw = s.checked(role)[0]["teacher"]
        refs[s.config(role)["limit"]] = {
            key: v[1] for key, v in t.search.year.other.categories(raw).items()
        }
    if set(refs) != {24, 768}:
        raise ValueError("Unexpected teacher budget")
    scores, details, costs = [], [], []
    for k in a.LAYOUTS:
        if not marker(k, ORDER[0]).exists():
            continue
        base = prior(k)
        for arm in (START, *ORDER):
            file = marker(k, arm)
            if not file.exists():
                continue
            result = base if arm == START else checked(key(k, arm), y.MODE)
            data = read(file)["data"]
            costs.append(
                row(
                    k,
                    arm,
                    f"{sum(data['buffers'].values()):,.2f}",
                    f"{sum(data[j]['seconds'] for j in s.LABELS):.2f}",
                )
            )
            for task in y.TASKS:
                label = "Both " + task
                now = result[label]
                x, z = [result[tag + " " + task] for tag in s.LABELS.values()]
                if now != x & z:
                    raise ValueError("Unmatched wording")
                scores.append(
                    row(
                        k,
                        arm,
                        task,
                        len(x),
                        len(z),
                        len(now),
                        len(now - base[label]),
                        len(base[label] - now),
                    )
                )
                for budget, gold in refs.items():
                    r = gold[label]
                    details.append(
                        row(
                            k,
                            arm,
                            task,
                            budget,
                            len(r),
                            len(now & r),
                            len(r - now),
                            len(now - r),
                            len((now - base[label]) & r),
                            len((base[label] - now) & r),
                        )
                    )
    return [
        "### Did the fixed search edits transfer to another year?",
        "",
        "The [separate year protocol](ACTIVATIONS.md#does-separating-the-two-paths-transfer-to-another-year) uses the same adapters as the first two catalogs. Each wording has 120 searches, including 60 pairs with opposite verdicts, and 24 readings. Both requires success on the same item in both wordings. Changes refer to the original adapter on that layout. Restore reopens the original and checks all actions.",
        "",
        "| Layout | File | Test | Familiar | Reworded | Both | Gained | Lost |",
        "|---|---|---|" + "---:|" * 5,
        *scores,
        "",
        "Students use 24 tokens per action. Kept and Missed partition the teacher's successes under both wordings. Extra counts other student successes. Gained and Lost count changes among teacher successes.",
        "",
        "| Layout | File | Test | Budget | Teacher | Kept | Missed | Extra | Gained | Lost |",
        "|---|---|---|" + "---:|" * 7,
        *details,
        "",
        "Reported server buffers and elapsed generation time cover both wordings.",
        "",
        "| Layout | File | MiB | Seconds |",
        "|---|---|---:|---:|",
        *costs,
        "",
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
