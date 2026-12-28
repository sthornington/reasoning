"""Cross the system note with the response boundary on the same opening prompts."""

import argparse
import time
from collections import Counter
from pathlib import Path

import action_replay as a
from inquiry import write
from skills_probe import digest
from width_study import read

t, e, p = a.t, a.e, a.p
ROOT = p.ROOT / "boundary"
FILES = {
    p.SOURCE: "2.08B",
    "fold-protect": "1.71B",
    t.x.DONOR: "2.69B",
    e.TRAINED: "3.22B",
}
POLICIES = {
    "native": (True, True),
    "open": (True, False),
    "note": (False, True),
    "closed": (False, False),
}
SUFFIX = [35, 6566, 1058]
CAP = e.pr.MODES["deliberating"]
CATEGORIES = ("cut", "missing", "empty", "format", "parsed")


def advice():
    path = e.rev.path_for("student") / "SYSTEM_PROMPT.txt"
    if not path.exists():
        path = Path.home() / ".cache/reasoning/models" / path.relative_to("/models")
    return "\n\n" + path.read_text()


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown file")
    return ROOT / k / "opening.json"


def spec(k):
    return {
        "version": 1,
        "source": t.spec(k, "deliberating"),
        "note": digest(advice()),
        "prompts": digest(a.stages()[0]),
        "cap": CAP,
        "suffix": SUFFIX,
        "policies": digest(POLICIES),
    }


def category(ids, opened, action):
    if ids[-1] != 2:
        return "cut"
    if opened and 35 not in ids:
        return "missing"
    if opened and ids[-2] == 35:
        return "empty"
    return "format" if action[0] == "invalid" else "parsed"


def first(q, action, cat):
    if q["need"] == "read":
        return (
            action[0] == "answer"
            and e.score(q, [[*action, 1]], cat, CAP, t.book)["minimal"]
        )
    return action == ["facts", q["name"]]


def score(rows, cat):
    if set(rows) != set(POLICIES):
        raise ValueError("Incomplete comparison")
    out = {}
    for key, (opened, _) in POLICIES.items():
        counts = Counter()
        limit = CAP if opened else CAP - len(SUFFIX)
        for q, row in zip(t.panel(), rows[key], strict=True):
            code = row["state"]
            act = row["action"]
            n = row["length"]
            if (
                q["uid"] != row["uid"]
                or not 0 < n <= limit
                or code not in CATEGORIES
                or (code == "cut" and (n != limit or act != ["cutoff", ""]))
                or (code in ("empty", "missing") and not opened)
                or (code in ("empty", "missing", "format") and act != ["invalid", ""])
                or (code == "parsed" and act[0] not in ("facts", "web", "answer"))
            ):
                raise ValueError("Unexpected opening record")
            counts[code] += 1
            counts["tokens"] += n
            if first(q, act, cat):
                counts["read" if q["need"] == "read" else "request"] += 1
        out[key] = counts
    return out


async def evaluate(engine, mode, items=None):
    if mode != "deliberating" or items is not None or engine.advice != advice():
        raise ValueError("Wrong student setup")
    model = engine.engine
    prompts = a.stages()[0]
    data = {}
    for key, (opened, note) in POLICIES.items():
        ids = []
        for q, (system, user) in prompts:
            seq = model.client.tokens(system + (engine.advice if note else ""), user)
            if (
                seq[-4:] != [34, *SUFFIX]
                or seq[:2] != [1, 17]
                or len(seq) + CAP >= e.pr.CONTEXT
            ):
                raise ValueError("Wrong template")
            ids.append(seq[:-3] if opened else seq)
        model.mode = "deliberating" if opened else "direct"
        limit = CAP if opened else CAP - len(SUFFIX)
        rows = []
        for start in range(0, len(ids), model.slots):
            now = time.monotonic()
            result = model.complete(ids[start : start + model.slots], limit)
            for j, reply in enumerate(result):
                text, n, done = model.decode(reply, limit)
                act = e.parse(text, done, t.book)
                rows.append(
                    {
                        "uid": prompts[start + j][0]["uid"],
                        "action": act,
                        "length": n + int(done),
                        "state": category(reply["tokens"], opened, act),
                    }
                )
            model.calls.append(
                [
                    len(result),
                    sum(z["tokens_predicted"] for z in result),
                    time.monotonic() - now,
                ]
            )
        data[key] = rows
        print(key, Counter(z["state"] for z in rows), flush=True)
    model.mode = mode
    return data


def checked(k):
    data = read(marker(k))
    if data["spec"] != spec(k) or data["digest"] != digest(data["rows"]):
        raise ValueError("Changed diagnostic")
    results = score(data["rows"], read(t.h.SNAPSHOT))
    if t.marker(k, "deliberating").exists():
        t.checked(k, "deliberating")
        original = read(t.marker(k, "deliberating"))["rows"]
        results["native"]["drift"] = sum(
            s["action"] + [s["length"]] != row["actions"][0]
            for s, row in zip(data["rows"]["native"], original, strict=True)
        )
    return results


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "boundary-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "action_boundary.py",
                k,
            ),
            (t.h.SNAPSHOT, t.marker("teacher", "deliberating")),
        )


def report():
    from followups import row

    lines = []
    for k, label in FILES.items():
        if not marker(k).exists():
            continue
        data = checked(k)
        for key, (opened, note) in POLICIES.items():
            stats = data[key]
            lines.append(
                row(
                    label,
                    "Open" if opened else "Closed",
                    "Yes" if note else "No",
                    *(stats[x] for x in CATEGORIES),
                    stats["request"],
                    stats["read"],
                    stats.get("drift", "–"),
                )
            )
    if not lines:
        return []
    return [
        "## Does the student reach the final action?",
        "",
        "Repeat the same 96 opening prompts, crossing the [response marker and system note](ACTIVATIONS.md#can-the-student-open-and-close-its-own-response). Budget is 768 tokens, including three supplied tokens for the closed setting. Each row counts timeouts, completed replies missing a close marker, replies ending at that marker, malformed final actions and parsed actions. A parsed action can still be wrong. The last column compares the parsed action and length with a previous autonomous run under the same open policy with the note, where available.",
        "",
        "| File | Start | Note | Limit | Missing | Empty | Malformed | Parsed | Right card /72 | Read /24 | Changed /96 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=FILES)
    k = parser.parse_args().key
    cfg = spec(k)
    rows, cost = e.run_student(
        k, "deliberating", marker(k).parent, evaluate_panel=evaluate
    )
    score(rows, read(t.h.SNAPSHOT))
    write(marker(k), {"spec": cfg, "rows": rows, "cost": cost, "digest": digest(rows)})
    checked(k)
