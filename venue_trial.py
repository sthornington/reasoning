"""Fresh equal-length evidence test for the effect of sorting before the first cut."""

import argparse
import random

import criterion_trial as t
from inquiry import write
from skills_probe import digest
from width_study import read

MODE = "direct"
ROOT = t.residual.ROOT / "venue"
SYSTEM = "Use only this seating register. Reply with just YES or NO. If the requested room is absent, reply UNKNOWN."
SEED = 623019
FILES = {
    k: t.FILES[k]
    for k in (
        "teacher",
        "distilled-plain",
        t.residual.b.SOURCE,
        "distilled-energy",
        "cut-before",
        "cut-joint",
        "cut-after",
        *t.REPAIRS,
        t.p.SOURCE,
        t.r.SOURCE,
    )
}


def panel():
    rng = random.Random(SEED)
    rooms = rng.sample(range(100, 990), 48)
    levels = rng.sample(range(23, 94), 16)
    rows = []
    for group, cutoff in enumerate(levels):
        a, b, c = rooms[3 * group : 3 * group + 3]
        for up in (False, True):
            phrase = "at least" if up else "fewer than"
            question = f"Does room {a} have {phrase} {cutoff} seats?"
            for high, decoy in ((0, 0), (0, 1), (1, 0), (1, 1), (None, group % 2)):
                side = high if high is not None else group // 8
                target = cutoff + ((group // 2) % 2 if side else -1)
                distractor = cutoff + (4 if decoy else -4)
                items = [
                    f"Room {a if high is not None else c} seats {target}.",
                    f"Room {b} seats {distractor}.",
                ]
                if (group // 4 + group) % 2:
                    items.reverse()
                ok = (target >= cutoff) if up else (target < cutoff)
                rows.append(
                    {
                        "uid": f"room-{group}-{int(up)}-{high}-{decoy}",
                        "user": "\n".join([*items, question]),
                        "group": group,
                        "up": up,
                        "hit": high,
                        "decoy": decoy,
                        "gold": "UNKNOWN" if high is None else ("YES" if ok else "NO"),
                    }
                )
    rng.shuffle(rows)
    if len({q["user"] for q in rows}) != 160:
        raise ValueError("Incomplete venue panel")
    return rows


def marker(k, mode=MODE):
    if mode != MODE or k not in FILES:
        raise ValueError("Unexpected deployment")
    return ROOT / k / "result.json"


def spec(k, mode=MODE):
    return {**t.spec(k, mode), "prompts": digest((SYSTEM, panel()))}


async def evaluate(engine, mode, items=None):
    return await t.evaluate(engine, mode, items, questions=panel(), system=SYSTEM)


def checked(k):
    doc = read(marker(k))
    if doc["spec"] != spec(k) or digest(doc["rows"]) != doc["digest"]:
        raise ValueError("Changed venue evidence")
    return t.score(doc["rows"], MODE, questions=panel())


def save(k, rows, cost):
    expected = t.score(rows, MODE, questions=panel())
    write(
        marker(k), {"spec": spec(k), "rows": rows, "digest": digest(rows), "cost": cost}
    )
    if checked(k) != expected:
        raise ValueError("Venue replay mismatch")
    print(k, expected["known"], expected["missing"], expected["all"], flush=True)


async def teacher(engine, k):
    if not marker(k).exists():
        save(k, await evaluate(engine, MODE), {})
    checked(k)


def jobs():
    from campaign import Work

    for k in FILES:
        if k != "teacher":
            yield Work(
                "venue-" + k,
                marker(k),
                (
                    "flock",
                    ".local/gpu.lock",
                    ".local/research-tools/bin/python",
                    "-u",
                    "memory_watch.py",
                    "venue_trial.py",
                    k,
                ),
                (t.marker(k, MODE),),
            )


def repair_rows(record_path, stats):
    from followups import row

    r = t.residual
    if not stats.keys() & t.REPAIRS.keys():
        return []
    rec = r.checked()
    base = r.b.checked(r.SOURCE)
    added = r.b.f.N * t.c.d.RANK * (r.b.WIDTH + r.b.f.HIDDEN)
    original = stats[r.b.SOURCE]["wins"]
    before = stats[r.SOURCE]["wins"]
    out = []
    for k in (r.SOURCE, *t.REPAIRS):
        if k not in stats:
            continue
        now = stats[k]["wins"]
        cost = read(record_path(k, MODE))["cost"]
        out.append(
            row(
                "Measurements" if record_path is t.marker else "Rooms",
                "Cut" if k == r.SOURCE else r.ARMS[k],
                f"{base['parameters'] + added * (k != r.SOURCE):,}",
                f"{base['bytes'] + (0 if k == r.SOURCE else rec[k]['bytes']):,}",
                f"{sum(cost['buffers'].values()):,.2f}",
                f"{cost['seconds']:.2f}",
                len(original - before),
                len((original - before) & now),
                len(before - now),
                len(now - original - before),
            )
        )
    return out


def report():
    from followups import row

    r = t.residual
    out = []
    stats = {k: checked(k) for k in FILES if marker(k).exists()}
    if stats:
        out.extend(
            [
                "## Does the sorting result hold with a new register?",
                "",
                "The [new seating test](ACTIVATIONS.md#does-the-sorting-result-hold-in-a-new-setting) always shows two records. Known requires answering a question with enough evidence. Both answers must be right after reversing the direction, changing the requested capacity or changing an unrelated one. Unknown requires recognizing a missing room. Extra counts unwarranted abstentions. Full requires all ten answers in a group. Lost and Added compare with the 120B teacher under the same 24-token policy. A dash means pending.",
                "",
                "| File | Known /128 | Direction /64 | Value /64 | Decoy /64 | Unknown /32 | Extra /128 | Full /16 | Invalid | Limit | Lost | Added |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k, score in stats.items():
            delta = ("–", "–")
            if "teacher" in stats:
                full = stats["teacher"]["wins"]
                delta = (len(full - score["wins"]), len(score["wins"] - full))
            out.append(
                row(
                    FILES[k],
                    *(
                        score[m]
                        for m in (
                            "known",
                            "reverse",
                            "number",
                            "stable",
                            "missing",
                            "extra",
                            "all",
                            "invalid",
                            "cut",
                        )
                    ),
                    *delta,
                )
            )
        out.append("")
    if not r.DONE.exists():
        return out
    rec = r.checked()
    real, control = [100 * r.mean(rec[k]["reduction"]) for k in r.ARMS]
    out.extend(
        [
            "## Can a low-rank prediction replace discarded outputs?",
            "",
            f"Using [eight prompt positions](ACTIVATIONS.md#can-the-uncut-model-predict-what-the-first-cut-discarded) per example, we fit rank-eight adapters to predict the contribution of the channels removed after sorting 19 layers. On 72 separate calibration prompts, the aligned prediction reduced mean squared residual error by {real:.1f}% relative to zero correction, averaged as a fraction within each layer. Shuffling its output coordinates gave a reduction of {control:.1f}%. This diagnostic uses the intact inputs at each layer.",
            "",
            "Both deployments use the same 2.69B file. Lost in cut counts the 3.22B sorted parent's successes lost in the unadapted cut. Restored counts those recovered. Further losses count previously correct answers in the unadapted cut that became wrong. New counts successes neither original file achieved. Each panel has 160 questions. GPU buffers include the model, cache, computation and any adapter. Seconds cover one batched generation pass excluding startup.",
            "",
            "| Panel | Edit | Parameters | Bytes | GPU MiB | Seconds | Lost in cut | Restored | Further losses | New |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    measurements = {
        k: t.checked(k, MODE)
        for k in (r.b.SOURCE, r.SOURCE, *t.REPAIRS)
        if t.marker(k, MODE).exists()
    }
    out.extend(repair_rows(t.marker, measurements))
    out.extend(repair_rows(marker, stats))
    return [*out, ""]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(k for k in FILES if k != "teacher"))
    k = parser.parse_args().model
    rows, cost = (
        t.adapter(k, MODE, config=spec, path=marker, evaluator=evaluate)
        if k in t.REPAIRS
        else t.e.run_student(k, MODE, marker(k).parent, evaluate_panel=evaluate)
    )
    save(k, rows, cost)
