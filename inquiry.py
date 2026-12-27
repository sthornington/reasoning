"""Two-search decisions under changed or missing evidence, with a no-tool control."""

import json
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from local_archive import Search
from skills_probe import digest

ROOT = Path(".local/results/inquiry")
RULE = (
    "Solve the request using only the provided information. You can search the directory twice. "
    "For a lookup reply SEARCH followed by one name, with nothing else. "
    "Once you can decide, reply with A or B and the number of the decisive report, e.g. B 712. "
    "Use the current correction if present. If evidence is insufficient after searching, reply UNKNOWN."
)
VARIANTS = ("original", "changed", "missing", "irrelevant", "supplied")
SIZES = {"fit": 128, "dev": 24, "test": 80, "confirm": 80, "blind": 80}
TOPICS = {
    "blind": [
        ("theatre", "microphone", "distortion", "outdoor", "indoor", "smaller"),
        ("farm", "sprayer", "coverage", "windy", "still", "larger"),
    ],
    "fit": [
        ("studio", "compressor", "file size", "text", "photo", "smaller"),
        ("workshop", "printer", "throughput", "matte", "glossy", "larger"),
    ],
    "dev": [
        ("store", "display", "brightness", "day", "night", "larger"),
        ("depot", "scanner", "latency", "wireless", "wired", "smaller"),
    ],
    "test": [
        ("observatory", "sensor", "error", "cold", "warm", "smaller"),
        ("museum", "projector", "contrast", "indoor", "outdoor", "larger"),
    ],
    "confirm": [
        ("press", "paper", "durability", "wet", "dry", "larger"),
        ("campus", "van", "noise", "loaded", "empty", "smaller"),
    ],
}


@dataclass(frozen=True)
class Trial:
    uid: str
    family: str
    variant: str
    question: str
    docs: tuple
    first: str
    second: str
    answer: str
    report: int
    index_doc: str
    needed: str


def cases(split, n=None):
    rng = random.Random(
        {"fit": 11235, "dev": 9871, "test": 73231, "confirm": 37645, "blind": 818548}[
            split
        ]
    )
    names = set()

    def name():
        while True:
            s = "".join(
                rng.choice("bcdfghjklmnprstvz") + rng.choice("aeiou") for _ in range(4)
            ).title()
            if s not in names:
                names.add(s)
                return s

    rows = []
    for i in range(n or SIZES[split]):
        org, device, metric, first_mode, second_mode, direction = TOPICS[split][i % 2]
        mode, other = rng.sample([first_mode, second_mode], 2)
        first, second, wrong = name(), name(), name()
        r1, r2, r3 = rng.sample(range(101, 990), 3)
        a, b = rng.sample(range(21, 96), 2)
        # Hold B fixed. A moves to the other side by an independently sampled amount.
        alt = b + (1 if a < b else -1) * rng.randrange(2, 18)
        old = rng.choice([a, alt])
        x, y = rng.sample(range(11, 99), 2)
        u, v = rng.sample(range(11, 99), 2)
        if split == "fit":
            q = f"At the {first} {org}, pick the {device} (A or B) with the {direction} {metric} in {mode} mode. Cite the report number."
            link = f"The {first} {org} files its {device} tests under {second}."
        elif split == "dev":
            q = f"Choose A or B for {org} {first}. Which {device} has {direction} {metric} under {mode} conditions? Include the report number."
            link = f"{first} {org} uses {second} as its test series."
        elif split == "blind":
            q = f"Which {device} should the {first} {org} obtain for {mode} use if {direction} {metric} is preferred? Return the option and report number."
            link = f"{first} {org} registered its {device} benchmarks as {second}."
        elif split == "test":
            preference = "minimize" if direction == "smaller" else "maximize"
            q = f"{org.title()} {first} needs a {device} for {mode} operation. To {preference} {metric}, which should it buy, A or B? Give the supporting report number."
            link = f"For {first}, see the {device} evaluations in series {second}."
        else:
            preference = "least" if direction == "smaller" else "greatest"
            q = f"We need the {device} with the {preference} {metric} when {mode}. Recommend A or B to {first} {org} and identify the report."
            link = f"{first} {org} commissioned a comparison. Its archive identifier is {second}."
        order = rng.sample([0, 1, 2], 3)
        for variant in VARIANTS:
            current = alt if variant == "changed" else a
            choice = "A" if (current < b) == (direction == "smaller") else "B"
            if split == "blind":
                target = f"{second} report {r1}, {mode} mode. {metric.title()} A {old}, B {b}. An erratum amends the value for A to {current}."
                foil = f"{second} report {r2}, {other} mode. {metric.title()} A {x}, B {y}."
            elif split in ("test", "confirm"):
                target = f"Report {r1} ({second}, {mode}). {metric.title()} measured B {b}, A {old}. Correction to A, use {current}."
                foil = f"Report {r2} ({second}, {other}). {metric.title()} measured B {y}, A {x}."
            else:
                target = f"{second} report {r1}, {mode} mode. {metric.title()} A {old}, B {b}. Correction replaces A with {current}."
                foil = f"{second} report {r2}, {other} mode. {metric.title()} A {x}, B {y}."
            if variant == "irrelevant":
                foil += f" New correction replaces B with {v}."
            if variant == "missing":
                target = target.replace(second, wrong)
            decoy = f"Report {r3}, {wrong} series in {mode} mode. {metric.title()} A {u}, B {v}."
            # Each decision gets its own version of the same directory.
            docs = tuple([link] + [[target, foil, decoy][j] for j in order])
            question = q
            if variant == "supplied":
                joined = " ".join(s for s in docs if s != decoy)
                question = q + "\nHere are the complete records. " + joined
            rows.append(
                Trial(
                    f"{split}-{i}-{variant}",
                    device,
                    variant,
                    question,
                    docs,
                    first,
                    second,
                    "UNKNOWN" if variant == "missing" else choice,
                    r1,
                    link,
                    target,
                )
            )
    return rows


def directory(rows):
    # One search index per variant. Preserve task-local order of records.
    return {
        v: Search([text for r in rows if r.variant == v for text in r.docs])
        for v in VARIANTS
    }


def retrieve(db, query, seen):
    return [
        db.docs[k] for k in db.query(query, 2 + len(seen)) if db.docs[k] not in seen
    ][:2]


def prompt(case, seen, calls):
    context = case.question
    if seen:
        context += "\nRetrieved records\n" + "\n".join(seen)
    context += f"\nSearches left: {2 - calls}."
    return RULE, context


def parse(text, done=True):
    if done:
        value = text.strip()
        if value.upper() == "UNKNOWN":
            return "answer", "UNKNOWN"
        match = re.fullmatch(r"[AB]\s+[0-9]{3}", value, re.IGNORECASE)
        if match:
            return "answer", " ".join(value.upper().split())
        match = re.fullmatch(r"SEARCH\s+([A-Za-z]+)", value, re.IGNORECASE)
        if match:
            return "search", match.group(1)
    return "invalid", ""


def rollout(engine, rows):
    catalogs = directory(rows)
    pending = [(row, [], []) for row in rows]
    results = []
    for turn in range(3):
        next_turn = []
        for i in range(0, len(pending), 48):
            batch = pending[i : i + 48]
            outputs = engine.generate(
                [prompt(r, docs, turn) for r, docs, _ in batch], 24
            )
            for (r, docs, queries), (text, _, done) in zip(batch, outputs, strict=True):
                action, value = parse(text, done)
                if action == "search" and turn < 2:
                    db = catalogs[r.variant]
                    more = retrieve(db, value, docs)
                    next_turn.append(
                        (r, list(dict.fromkeys(docs + more)), queries + [value])
                    )
                    continue
                supplied = r.variant == "supplied"
                missing = r.variant == "missing"
                got_link = r.index_doc in docs
                got_report = r.needed in docs and not missing
                covered = got_link and (
                    got_report
                    if not missing
                    else any(q.casefold() == r.second.casefold() for q in queries)
                )
                grounding = not queries if supplied else covered
                correct = action == "answer" and value == expected(r)
                results.append(
                    {
                        "uid": r.uid,
                        "variant": r.variant,
                        "family": r.family,
                        "queries": queries,
                        "prediction": text,
                        "done": done,
                        "correct": correct,
                        "grounded": grounding and correct,
                        "link": got_link,
                        "report": got_report,
                        "unsupported": action == "answer"
                        and value != "UNKNOWN"
                        and not (supplied or got_link and got_report),
                        "invalid": action != "answer",
                    }
                )
        pending = next_turn
    assert not pending and len(results) == len(rows)
    return results


def expected(r):
    return r.answer if r.answer == "UNKNOWN" else f"{r.answer} {r.report}"


def curriculum(rows):
    catalogs = directory(rows)
    seen = set()
    items = []
    for r in rows:
        docs = []
        db = catalogs[r.variant]
        actions = [] if r.variant == "supplied" else [r.first, r.second]
        for j, key in enumerate(actions + [None]):
            system, user = prompt(r, docs, j)
            if user not in seen:
                seen.add(user)
                items.append(
                    {
                        "uid": f"{r.uid}-{j}",
                        "kind": f"search{j + 1}" if key else "answer",
                        "system": system,
                        "user": user,
                        "gold": f"SEARCH {key}" if key else expected(r),
                    }
                )
            if key:
                docs = list(dict.fromkeys(docs + retrieve(db, key, docs)))
        if actions:
            assert r.index_doc in docs and (r.needed in docs) == (
                r.variant != "missing"
            )
    return items


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def summarize(results):
    return {
        variant: sum(r["grounded"] for r in results if r["variant"] == variant)
        for variant in VARIANTS
    }


def measure(engine, rows, path):
    key = digest([asdict(r) for r in rows])
    if path.exists():
        assert json.loads(path.read_text())["digest"] == key
        return
    start = time.monotonic()
    results = rollout(engine, rows)
    write(path, {"rows": results, "digest": key})
    print(path.name, summarize(results), round(time.monotonic() - start, 2), flush=True)


def demonstrate(engine, path):
    examples = curriculum(cases("fit"))
    if not path.exists():
        outputs = []
        for j in range(0, len(examples), 48):
            chunk = examples[j : j + 48]
            for item, (text, _, done) in zip(
                chunk,
                engine.generate([(x["system"], x["user"]) for x in chunk], 24),
                strict=True,
            ):
                outputs.append(
                    {
                        "uid": item["uid"],
                        "text": text,
                        "done": done,
                        "verified": done
                        and text.strip().casefold() == item["gold"].casefold(),
                    }
                )
            print(
                "demonstrations",
                len(outputs),
                sum(x["verified"] for x in outputs),
                flush=True,
            )
        write(path, {"rows": outputs, "digest": digest(examples)})


def run_teacher(engine):
    demonstrate(engine, ROOT / "demonstrations.json")
    for split in ("dev", "test", "confirm"):
        measure(engine, cases(split), ROOT / f"teacher-{split}.json")
