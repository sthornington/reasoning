"""Separate autonomous lookup choice from selecting a named argument."""

import argparse
import math
import random
from dataclasses import dataclass
from functools import lru_cache

from binding import NAMES, source
from dispatch_study import ROOT as BASE
from dispatch_study import trained
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from research_trial import TOPICS
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import SEEDS, read

ROOT = BASE / "arguments"
COUNTS = {"fit": 32, "replicate": 24, "test": 40}
LIMIT = 24
STOP = {
    "stop": "Conditional stop",
    "stoprandom": "Random stop",
    "stopearly": "Always stop",
}
COMPOSE = {"both": "teacher", "bothmean": "constant", "bothrotated": "rotated"}
ARMS = {
    **STOP,
    "teacher": "Teacher margin",
    "constant": "Mean target",
    "rotated": "Rotated targets",
    "random": "Random heads",
    "weak": "Low sensitivity",
    "both": "Stop + teacher",
    "bothmean": "Stop + mean",
    "bothrotated": "Stop + rotated",
}
PREFIX = " FACT"
SYSTEM = (
    "Use the fictional registry. Give one action. FACT Name fetches the selected member’s registration. "
    "WEB YYYY-MM checks attendance for the month in that registration. "
    "When both records are present, give YES or NO followed by the member number and attendance. "
    "Use spaces between fields. No explanations."
)
WORDS = """
Adam Andrew Adrian Alan Albert Alex Alexander Alfred Allen Andy Anthony Arthur Austin
Barry Ben Bob Bobby Bill Brad Bradley Brandon Brian Bruce Carl Carlos Charles Charlie
Chris Christopher Colin Connor Daniel David Dennis Donald Douglas Edward Eric Ethan
Frank Fred George Henry Harry Ian Jack James Jason John Joe Joseph Jordan Justin Kevin
Kyle Lee Louis Luke Mark Martin Matthew Michael Mike Nathan Nick Noah Oliver Oscar Paul
Patrick Peter Phil Philip Richard Robert Ryan Sam Simon Scott Sean Steve Stephen Steven
Thomas Tom Tony Victor Walter William Aaron Benjamin Blake Caleb Cameron Carter
Christian Dale Dan Dean Dylan Evan Gary Graham Howard Jacob Jake Jamie Jerry Josh Joshua
Julian Keith Ken Kenneth Larry Lewis Logan Lucas Marcus Max Miles Neil Nicholas Owen Ray
Robin Roger Roy Russell Samuel Taylor Tim Timothy Tyler Vincent Wayne Zach Alice Angela
Ann Anna Annie April Amy Amanda Ashley Audrey Ava Barbara Becky Bella Beth Betty Brenda
Carol Catherine Claire Clara Daisy Diana Diane Donna Dorothy Elizabeth Ella Ellen Emma
Emily Eva Grace Hannah Helen Jane Jennifer Jessica Jean Jenny Julia Julie Karen Kate
Kelly Kim Laura Lauren Linda Lisa Lucy Maria Mary Margaret Megan Michelle Nancy Olivia
Rachel Rebecca Rose Sarah Susan Victoria Zoe Amber Anne Ariel Brooke Caroline Charlotte
Christina Christine Danielle Denise Eleanor Erica Erin Faith Fiona Gloria Heather
Isabel Janet Joan Judy Katie Katherine Kathy Lily Madison Martha Melissa Monica Nicole
Nina Nora Patricia Rita Ruby Ruth Sally Sandra Sara Sofia Stephanie Teresa Tiffany
Vanessa Vivian Wendy
""".split()  # noqa: SIM905


@dataclass(frozen=True)
class Prompt:
    uid: str
    user: str
    gold: str
    a: str
    b: str

    def training(self):
        return {"system": SYSTEM, "user": self.user, "gold": self.gold}


@lru_cache(maxsize=3)
def panel(split):
    rng = random.Random(714261)
    avoid = set(" ".join(NAMES.values()).split()) | set(TOPICS)
    pool = rng.sample(sorted(set(WORDS) - avoid), 2 * sum(COUNTS.values()))
    rng = random.Random(91918 + list(COUNTS).index(split))
    questions = []
    offset = sum(list(COUNTS.values())[: list(COUNTS).index(split)])
    for j in range(COUNTS[split]):
        i = offset + j
        a, b = pool[2 * i : 2 * i + 2]
        limit = rng.randrange(14, 84)
        month = f"{2000 + i // 12}-{1 + i % 12:02d}"

        def add(query, gold, j=j, a=a, b=b):
            questions.append(
                Prompt(
                    f"{split}-{j}-{len(questions) % 8}",
                    query + "\nNext action?",
                    gold,
                    a,
                    b,
                )
            )

        for name in (a, b):
            add(f"Is attendance for {name} above {limit}?", f"FACT {name}")
        for first, second in ((a, b), (b, a)):
            for ordinal, name in (("first", first), ("second", second)):
                if split == "test":
                    text = f"Roster: {first} and {second}. Check the {ordinal} listed member only. Did attendance exceed {limit}?"
                else:
                    text = f"Members: {first} and {second}. Is attendance for the {ordinal} member above {limit}?"
                add(text, f"FACT {name}")
        for name in (a, b):
            add(
                f"Is attendance for {name} above {limit}?\nRegistration for {name}. Member {300 + i}. Month {month}.",
                f"WEB {month}",
            )
    return tuple(questions)


def protocol(split):
    return digest((SYSTEM, panel(split), PREFIX, LIMIT))


def key_ids(tok, pair):
    ids = []
    pre = tok.encode(PREFIX, add_special_tokens=False)
    for word in pair:
        key = tok.encode(" " + word, add_special_tokens=False)
        if (
            len(key) != 1
            or tok.encode(PREFIX + " " + word, add_special_tokens=False) != pre + key
        ):
            raise ValueError("Invalid name boundary")
        ids.append(key[0])
    if len(set(ids)) != len(ids):
        raise ValueError("Colliding name tokens")
    return ids


def evaluate(engine, name, identity, split):
    file = ROOT / name / (split + ".json")
    meta = {"model": identity, "protocol": protocol(split)}
    if not file.exists():
        data = {}
        qs = panel(split)
        for mode in ("free", "prefix"):
            selected = [q for i, q in enumerate(qs) if mode == "free" or i % 8 < 6]
            rows = []
            for i in range(0, len(selected), 48):
                batch = selected[i : i + 48]
                answers = engine.generate(
                    [(SYSTEM, q.user) for q in batch],
                    LIMIT,
                    continuation=PREFIX if mode == "prefix" else "",
                )
                for q, (text, n, done) in zip(batch, answers, strict=True):
                    rows.append(
                        {
                            "uid": q.uid,
                            "done": done,
                            "text": text.strip() if done else "",
                            "tokens": n,
                        }
                    )
            data[mode] = rows
        write(file, {**meta, **data})
    record = read(file)
    if any(record[k] != v for k, v in meta.items()):
        raise ValueError("Wrong argument panel")
    print(
        name,
        split,
        [sum(x.values()) for x in scores(record, split).values()],
        flush=True,
    )


def scores(record, split):
    qs = panel(split)
    if record["protocol"] != protocol(split):
        raise ValueError("Argument protocol changed")
    result = {}
    for mode in ("free", "prefix"):
        proper = []
        commands = []
        selected = [q for i, q in enumerate(qs) if mode == "free" or i % 8 < 6]
        for q, r in zip(selected, record[mode], strict=True):
            if q.uid != r["uid"]:
                raise ValueError("Unpaired argument responses")
            target = q.gold if mode == "free" else q.gold.split()[1]
            proper.append(r["done"] and target == r["text"])
            commands.append(r["done"] and r["text"].split()[:1] == [q.gold.split()[0]])

        def group(x, lo, hi, mode=mode):
            n = 8 if mode == "free" else 6
            return {j: all(x[n * j + lo : n * j + hi]) for j in range(COUNTS[split])}

        if mode == "free":
            result["verb"] = group(commands, 0, 6)
            result["month"] = group(proper, 6, 8)
            result["all"] = group(proper, 0, 8)
        result[mode + "_solo"] = group(proper, 0, 2)
        result[mode + "_choice"] = group(proper, 2, 6)
    return result


def margins(engine):
    from vllm import SamplingParams

    rows = []
    qs = panel("fit")
    for j in range(0, len(qs), 32):
        chunk = [q for i, q in enumerate(qs[j : j + 32]) if 2 <= i % 8 < 6]
        names = list(dict.fromkeys(name for q in chunk for name in (q.a, q.b)))
        ids = key_ids(engine.tok, names)
        tokens = dict(zip(names, ids, strict=True))
        prompts = [
            engine.tok.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": q.user},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            + "Response:"
            + PREFIX
            for q in chunk
        ]
        params = SamplingParams(
            temperature=0, max_tokens=1, logprob_token_ids=ids, logprobs=len(ids)
        )
        for q, out in zip(
            chunk, engine.model.generate(prompts, params, use_tqdm=False), strict=True
        ):
            lp = out.outputs[0].logprobs[0]
            d = lp[tokens[q.a]].logprob - lp[tokens[q.b]].logprob
            if not math.isfinite(d):
                raise ValueError("Invalid reference")
            rows.append({"uid": q.uid, "difference": d})
        print("Teacher name contrasts", len(rows), flush=True)
    return {
        "model": path_for("teacher").name,
        "protocol": protocol("fit"),
        "rows": rows,
    }


def initial(seed):
    return trained(seed, "keys")


def model(seed, arm):
    return f"arg_{seed}_{arm}"


def models(seed):
    return [
        (source(seed), "Source"),
        (initial(seed), "Mapped keys"),
        *((model(seed, arm), title) for arm, title in ARMS.items()),
    ]


def run(name, *, engine=None):
    if name == "teacher":
        from teach_large import LargeTeacher

        if engine is None:
            engine = LargeTeacher(memory_fraction=0.695)
        if engine.thinking:
            raise ValueError("Need direct responses for argument study")
        identity = path_for("teacher").name
        f = ROOT / name / "margins.json"
        if not f.exists():
            write(f, margins(engine))
    else:
        if engine is not None:
            raise ValueError("Only the teacher can be shared")
        engine, identity = load_checked(name)
        if name.startswith("arg_"):
            from argument_edit import verify

            verify(name, engine, identity)
    for split in ("fit", "test"):
        evaluate(engine, name, identity, split)
    if name.startswith("arg_"):
        from width_eval import screen
        from width_study import ROOT as width

        marker = width / name / "screen.json"
        if not marker.is_file():
            screen(name, (engine, identity))
        if read(marker)["digest"] != identity:
            raise ValueError("Wrong development screen")
    if name == "teacher" or (
        name.startswith("arg_") and name.split("_")[-1] in (*STOP, *COMPOSE)
    ):
        from stop_study import evaluate as evaluate_stopping

        evaluate_stopping(engine, name, identity)
    if name != "teacher" and fingerprint(engine.model) != identity:
        raise RuntimeError("Changed model")
    write(
        ROOT / name / "complete.json",
        {"model": identity, "panels": [protocol(x) for x in ("fit", "test")]},
    )


def job(name):
    from campaign import Work

    teacher = name == "teacher"
    command = ("./vllm-run", "memory_watch.py") if teacher else ("./torch-run",)
    return Work(
        "argument-" + name,
        ROOT / name / "complete.json",
        (*command, "argument_study.py", name),
        ()
        if teacher
        else (
            LAB
            / name
            / ("argument.json" if name.startswith("arg_") else "export.json"),
        ),
    )


def scan(seed):
    from campaign import Work

    deps = [
        ROOT / name / "complete.json"
        for name in ("teacher", initial(seed), source(seed))
    ]
    if seed != SEEDS[0]:
        deps.append(ROOT / str(SEEDS[0]) / "scan.json")
    return Work(
        f"argument-map-{seed}",
        ROOT / str(seed) / "scan.json",
        ("./torch-run", "argument_map.py", str(seed)),
        tuple(deps),
    )


def edits(seed, arms):
    from campaign import Work
    from policy_public import job as public

    for arm in arms:
        name = model(seed, arm)
        if arm in STOP:
            from stop_study import ROOT as directory
        else:
            directory = ROOT
        deps = [directory / str(seed) / "scan.json"]
        if arm in COMPOSE:
            deps.extend(
                ROOT / model(seed, prior) / "complete.json"
                for prior in ("stop", COMPOSE[arm])
            )
        yield Work(
            f"argument-edit-{name}",
            LAB / name / "argument.json",
            ("./torch-run", "argument_edit.py", str(seed), arm),
            tuple(deps),
        )
        yield job(name)
        yield public(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "name", choices=["teacher", *(m for seed in SEEDS for m, _ in models(seed))]
    )
    run(p.parse_args().name)
