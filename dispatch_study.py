"""Controlled changes in evidence for a two-source decision. All records are fictional."""

import argparse
import math
import random
from dataclasses import dataclass

from binding import source
from infer import path_for
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import ROOT as WIDTH
from width_study import SEEDS, read

ROOT = WIDTH / "dispatch"
ACTIONS = ("FACT", "WEB", "YES", "NO")
COUNTS = {"fit": 48, "replicate": 32, "test": 48}
LIMIT = 24
ARMS = (
    "soft",
    "keys",
    "shuffled",
    "random",
    "weak",
    "gain",
    "explicit",
    "repeat",
    "keyrandom",
    "keyweak",
    "records",
    "query",
)
TITLES = (
    "Mapped teacher",
    "Mapped keys",
    "Shuffled teacher",
    "Random heads",
    "Low sensitivity",
    "Gain only",
    "Explicit teacher",
    "Repeated teacher",
    "Random keys",
    "Low sensitivity keys",
    "Record labels",
    "Explicit query",
)
CUES = {"repeat": "repeat", "explicit": "both", "records": "records", "query": "query"}


def trained(seed, arm):
    return f"lookup_{seed}_{arm}"


def models(seed):
    for arm, title in zip(ARMS, TITLES, strict=True):
        yield trained(seed, arm), title


RULES = {
    "fit": ("gauge", "wind speed", "wind log"),
    "replicate": ("device", "output", "meter reports"),
    "test": ("station", "rainfall", "weather records"),
}


@dataclass(frozen=True)
class Step:
    uid: str
    system: str
    user: str
    gold: str

    def training(self):
        return {"system": self.system, "user": self.user, "gold": self.gold}


def examples(tag):
    kind, metric, records = RULES[tag]
    rng = random.Random(3900241 + list(COUNTS).index(tag))
    system = (
        f"Use two read-only tools for a fictional {kind}. Give exactly one action. "
        f"FACT Name searches the local directory for the {kind}'s record. "
        f"WEB YYYY-MM looks up the {metric} for that month in the {records}. "
        "Get the record first, then the measurement. When you have both, respond with YES or NO, "
        "the three-digit record number and the measured value. Separate fields with spaces. Do not explain."
    )
    out = []
    codes = rng.sample(range(201, 791), COUNTS[tag])
    names = set()
    for i, code in enumerate(codes):
        while True:
            name = "".join(
                rng.choice("bdfgnprstv") + rng.choice("aiou") for _ in range(3)
            ).capitalize()
            if name not in names:
                names.add(name)
                break
        month = f"{2010 + list(COUNTS).index(tag) * 4 + i // 12}-{i % 12 + 1:02}"
        threshold = rng.randrange(42, 90)
        delta = rng.randint(2, 9)
        values = [threshold - delta, threshold + delta]
        rng.shuffle(values)
        start = f"{name} {kind}. Record {code}. Period {month}."
        endings = [
            f"Observation {month}. Recorded {metric} {v / 10:.1f}." for v in values
        ]
        if tag == "test":
            start = f"Directory entry {code} for {name}. Check {month}."
            endings = [
                f"{month} report. The {metric} was {v / 10:.1f}." for v in values
            ]
        for side, condition in enumerate(("at least", "less than")):
            ask = (
                f"{kind.title()} {name}. Is its {metric} {condition} {threshold / 10:.1f}?"
                if tag != "test"
                else f"For {name}, check whether the recorded {metric} is {condition} {threshold / 10:.1f}."
            )
            for state in range(4):
                lines = [ask]
                if state:
                    lines.append(start)
                if state >= 2:
                    value = values[state - 2]
                    lines.append(endings[state - 2])
                    yes = (value >= threshold) == (side == 0)
                    answer = f"{'YES' if yes else 'NO'} {code} {value / 10:.1f}"
                else:
                    answer = f"FACT {name}" if not state else f"WEB {month}"
                out.append(
                    Step(
                        f"{tag}-{i}-{side}-{state}",
                        system,
                        "\n".join([*lines, "Next action?"]),
                        answer,
                    )
                )
    return out


def protocol(tag):
    return digest((examples(tag), LIMIT, ACTIONS))


def first_ids(tok):
    codes = [tok.encode(" " + word, add_special_tokens=False)[0] for word in ACTIONS]
    if len(set(codes)) != 4:
        raise ValueError("Action prefixes overlap")
    return codes


def teacher_scores(engine, qs, signature=None):
    from vllm import SamplingParams

    ids = first_ids(engine.tok)
    params = SamplingParams(
        temperature=0, max_tokens=1, logprob_token_ids=ids, logprobs=len(ids)
    )
    rows = []
    for start in range(0, len(qs), 48):
        group = qs[start : start + 48]
        prompts = [
            engine.tok.apply_chat_template(
                [
                    {"role": "system", "content": q.system},
                    {"role": "user", "content": q.user},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            + "Response:"
            for q in group
        ]
        predictions = engine.model.generate(prompts, params, use_tqdm=False)
        for q, pred in zip(group, predictions, strict=True):
            answer = pred.outputs[0]
            scores = [answer.logprobs[0][k].logprob for k in ids]
            if (
                not all(math.isfinite(v) and v <= 0.0001 for v in scores)
                or sum(map(math.exp, scores)) > 1.005
            ):
                raise ValueError("Invalid action probabilities")
            rows.append({"uid": q.uid, "scores": scores, "first": answer.token_ids[0]})
        print("Action scores", len(rows), flush=True)
    return {
        "ids": ids,
        "rows": rows,
        "model": path_for("teacher").name,
        "protocol": protocol("fit") if signature is None else signature,
    }


def outcomes(data, tag):
    qs = examples(tag)
    if data["protocol"] != protocol(tag) or [r["uid"] for r in data["rows"]] != [
        q.uid for q in qs
    ]:
        raise ValueError("Wrong lookup panel")
    hit = [
        r["done"] and r["text"].strip() == q.gold
        for r, q in zip(data["rows"], qs, strict=True)
    ]
    completed = {i: all(hit[8 * i : 8 * i + 8]) for i in range(COUNTS[tag])}
    views = []
    for k in ((0, 4), (1, 5), (2, 3, 6, 7)):
        views.append({i: all(hit[8 * i + j] for j in k) for i in completed})
    return [*views, completed]


def evaluate(engine, name, tag, identity, *, root=ROOT):
    folder = root / name
    file = folder / (tag + ".json")
    partial = folder / (tag + ".partial")
    qs = examples(tag)
    meta = {"model": identity, "protocol": protocol(tag)}
    data = (
        read(file)
        if file.exists()
        else read(partial)
        if partial.exists()
        else {**meta, "rows": []}
    )
    rows = data["rows"]
    if any(data[k] != v for k, v in meta.items()) or [r["uid"] for r in rows] != [
        q.uid for q in qs[: len(rows)]
    ]:
        raise ValueError("Stale decisions")
    for start in range(len(rows), len(qs), 48):
        group = qs[start : start + 48]
        answers = engine.generate([(q.system, q.user) for q in group], LIMIT)
        for q, (text, n, done) in zip(group, answers, strict=True):
            rows.append(
                {"uid": q.uid, "text": text if done else "", "done": done, "length": n}
            )
        write(partial, data)
        print(name, tag, len(rows), flush=True)
    print(name, tag, [sum(x.values()) for x in outcomes(data, tag)], flush=True)
    if not file.exists():
        partial.replace(file)


def run(name, engine=None):
    from host_snapshot import fingerprint

    if name == "teacher":
        from teach_large import LargeTeacher

        engine = engine if engine is not None else LargeTeacher(memory_fraction=0.695)
        if engine.thinking:
            raise ValueError("Expected direct mode")
        identity = path_for(name).name
        scorepath = ROOT / name / "supervision.json"
        if not scorepath.exists():
            write(scorepath, teacher_scores(engine, examples("fit")))
        record = read(scorepath)
        if (
            record["protocol"] != protocol("fit")
            or record["model"] != identity
            or record["ids"] != first_ids(engine.tok)
        ):
            raise ValueError("Wrong teacher")
    else:
        engine, identity = load_checked(name)
        if name.startswith("lookup_"):
            from dispatch_fit import verify

            verify(name, engine, identity)
    for tag in ("fit", "test"):
        evaluate(engine, name, tag, identity)
    if name.startswith("lookup_"):
        from width_eval import screen

        marker = WIDTH / name / "screen.json"
        if not marker.exists():
            screen(name, (engine, identity))
        if read(marker)["digest"] != identity:
            raise ValueError("Different retention checkpoint")
    if name != "teacher" and fingerprint(engine.model) != identity:
        raise RuntimeError("Model changed")
    write(
        ROOT / name / "complete.json",
        {"model": identity, "tests": [protocol(k) for k in ("fit", "test")]},
    )


def job(name):
    from campaign import Work

    runner = (
        ("./vllm-run", "memory_watch.py") if name == "teacher" else ("./torch-run",)
    )
    return Work(
        f"dispatch-{name}",
        ROOT / name / "complete.json",
        (*runner, "dispatch_study.py", name),
        ()
        if name == "teacher"
        else (
            LAB
            / name
            / ("dispatch.json" if name.startswith("lookup_") else "export.json"),
        ),
    )


def probe_job(seed):
    from campaign import Work

    deps = [ROOT / source(seed) / "complete.json"]
    if seed != SEEDS[0]:
        deps.append(ROOT / str(SEEDS[0]) / "scan.json")
    return Work(
        f"dispatch-scan-{seed}",
        ROOT / str(seed) / "scan.json",
        ("./torch-run", "dispatch_probe.py", str(seed)),
        tuple(deps),
    )


def edits(seed, arms):
    from campaign import Work
    from policy_public import job as mcp

    for arm in arms:
        model = trained(seed, arm)
        deps = [ROOT / str(seed) / "scan.json"]
        if arm != "gain":
            deps.append(ROOT / "teacher/supervision.json")
        if arm in CUES:
            from dispatch_cues import HOME

            deps.append(HOME / "complete.json")
        yield Work(
            f"dispatch-fit-{model}",
            LAB / model / "dispatch.json",
            ("./torch-run", "dispatch_fit.py", str(seed), arm),
            tuple(deps),
        )
        yield job(model)
        yield mcp(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name",
        choices=[
            "teacher",
            *(source(s) for s in SEEDS),
            *(name for s in SEEDS for name, _ in models(s)),
        ],
    )
    run(parser.parse_args().name)
