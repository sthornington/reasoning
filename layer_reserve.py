"""Apply the same 768-token reasoning and game policy to variable widths."""

import argparse

import layer_trial as t
import live_reserve as live
from width_study import read

MODE = "reserve"
ARMS = (
    "move-high",
    "move-random",
    "move-low",
    "donors",
    "add-high",
    "add-random",
    "add-low",
)
FILES = {
    "teacher": "120B teacher",
    t.INTACT: "Intact",
    t.BASE: "Cut",
    **{k: t.FILES[k] for k in ARMS},
}


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown allocation")
    if k not in ARMS:
        return live.path(k, "ordinary" if k == "teacher" else MODE)
    return t.a.ROOT / k / "reserve.json"


def spec(k):
    if k not in ARMS:
        return live.spec(k, "ordinary" if k == "teacher" else MODE)
    return {
        **live.spec(t.BASE, MODE),
        "role": "allocate-" + k,
        "model": t.a.checked(k)["sha256"],
        "runtime": t.runtime.checked(),
    }


def checked(k):
    data = read(marker(k))
    _, pairs, groups = live.check(data, spec(k))
    won = {key for key, value in pairs.items() if value}
    games = {g["uid"] for g in data["games"] if g["correct"]}
    return (
        won,
        games,
        groups,
        sum(call[0] for call in data["calls"]),
        sum(data["buffers"].values()),
    )


def jobs():
    from campaign import Work

    for k in ARMS:
        yield Work(
            "layer-reserve-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                "python3",
                "-u",
                "memory_watch.py",
                "layer_reserve.py",
                k,
            ),
            (
                t.marker(k),
                marker(t.BASE),
                marker(t.INTACT),
                marker("teacher"),
                live.INPUTS,
            ),
        )


def completion(data):
    # All individual questions precede the games in the call trace.
    rows = data["rows"]
    calls = [v for _, batch in data["calls"] for v in batch][: len(rows)]
    if (
        not rows
        or len(calls) != len(rows)
        or any(x["length"] != n for x, (n, _) in zip(rows, calls, strict=True))
    ):
        raise ValueError("Inconsistent question timings")
    distribution = [
        sum(state == value for n, state in calls)
        for value in ("closed", "limit", "early")
    ]
    if data["plan"]["role"] == "teacher":
        distribution = ["–"] * 3
    elif sum(distribution) != len(rows):
        raise ValueError("Missing student stopping state")
    return [
        sum(x["correct"] for x in rows),
        f"{sum(n for n, _ in calls) / len(rows):.1f}",
        *distribution,
        sum(not x["done"] for x in rows),
    ]


def report():
    from followups import row
    from reasoning_guard_report import TITLES

    if not marker(t.BASE).exists():
        return []
    stats = {k: checked(k) for k in FILES if marker(k).exists()}
    teacher, cut = stats["teacher"], stats[t.BASE]
    groups = teacher[2]
    lines = [
        "## Which layer allocations retain reasoning with time to deliberate?",
        "",
        "Use the [same 768-token policy](ACTIVATIONS.md#can-selective-restoration-work-at-the-original-cuts-parameter-count) for all students. The teacher ends its own reasoning. The students reserve space for an answer. Each pair requires both solutions. Lost counts earlier successes lost against each reference. The runs cover the same 112 pairs and 24 interactive games. The runtime changes with the variable widths. GPU buffers and batched seconds are reported separately.",
        "",
        "| File | Pairs /112 | Teacher pairs lost | Cut pairs lost | Games /24 | Teacher games lost | Cut games lost | GPU MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, (pairs, games, _, secs, mem) in stats.items():
        lines.append(
            row(
                FILES[k],
                len(pairs),
                len(teacher[0] - pairs),
                len(cut[0] - pairs),
                len(games),
                len(teacher[1] - games),
                len(cut[1] - games),
                f"{mem:,.2f}" if mem else "–",
                f"{secs:.1f}",
            )
        )
    lines.extend(
        [
            "",
            "| File | " + " | ".join(TITLES[key] + " /16" for key in groups) + " |",
            "|---|" + "---:|" * len(groups),
        ]
    )
    for k, (pairs, _, _, _, _) in stats.items():
        lines.append(row(FILES[k], *(len(pairs & set(ids)) for ids in groups.values())))
    lines.extend(
        [
            "",
            "### Did the student finish thinking before the deadline?",
            "",
            "The 224 individual replies exclude game turns. Tokens include the controller's inserted answer boundary. Closed means the student emitted its own closing marker. Limit means it had used 741 tokens without closing. Early means it had already emitted an end token instead. In the latter two cases the controller supplied a closing marker and answer prefix, leaving up to 24 tokens for the final response. Unfinished counts missing or incomplete final replies across all paths. The teacher uses a separate native stopping policy.",
            "",
            "| File | Correct /224 | Mean tokens | Closed | Limit | Early | Unfinished |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k in stats:
        lines.append(row(FILES[k], *completion(read(marker(k)))))
    return [*lines, ""]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=ARMS)
    k = parser.parse_args().key
    live.run_plan(
        marker(k), spec(k), model_path=t.a.path(k), executable=t.runtime.SERVER
    )
    checked(k)
