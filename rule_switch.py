"""Test rule following under two independent, answer-reversing prompt changes."""

import argparse
import itertools
import random
from functools import lru_cache

import fresh_rank as fresh
import rule_models as rm
import work_repeat as repeat
from inquiry import write
from skills_probe import Case, digest
from width_study import read

FILES, REDUCED, ADAPTERS = rm.FILES, rm.REDUCED, rm.ADAPTERS
ALL, TRAINED, BALANCE = rm.ALL, rm.TRAINED, rm.BALANCE
PROCESS = rm.PROCESS
REUSE = rm.REUSE
NULL = rm.NULL
PROTECT = rm.PROTECT
MATCH = rm.MATCH
BLEND = rm.BLEND
z, live = repeat.z, repeat.live
cp = z.cp
BASE = cp.BASE
INTACT = z.t.INTACT
ROOT = cp.t.ROOT / "rule-switch"
INPUTS = ROOT / "tokens.json"
SEED = 831905
SIZES = {"discovery": 12, "replication": 12, "train": 20, "eval": 12}
DOMAINS = ("logic", "riddle")
NAMES = (
    "Ava",
    "Ben",
    "Cleo",
    "Dan",
    "Elio",
    "Fran",
    "Gus",
    "Hana",
    "Izzy",
    "Jules",
    "Kai",
    "Lou",
)
LETTERS = "abcdefghkmnprstuvw"
TASKS = "8e2bd04314df8ab6685ef288c089d2ed3f0eca330fa2df2ed2bb6068253aaba6"
TOKENS = {
    "discovery": "af3fa9820d152eb71897faeb28ef07e01f0a3dd713dd37f3dd132c1d2cfb2585",
    "replication": "f64c8120dc3642571f33ff403dbb9969986d544eedf58b9ed43063453afde3b4",
    "train": "4072c96011fc169039229f120d8c961b643d79208fc9a7b186126ef9aaf2452e",
    "eval": "39dc0070a6b895e8c8bd71aac7b92a27fb4349a71004d0965b907b0ed9fbcb28",
}
PRODUCT = {f"track-24-{key}": label for key, label in cp.t.GATED_RULE.items()}
FACTORS = {f"track-24-{key}": label for key, label in cp.t.FACTOR_RULE.items()}
INVARIANT = {f"track-24-{key}": label for key, label in cp.t.INVARIANT_RULE.items()}
SIGNED = {f"track-24-{key}": label for key, label in cp.t.SIGNED_RULE.items()}
STRENGTH = {f"track-24-{key}": label for key, label in cp.t.STRENGTH_RULE.items()}
REFITS = {**INVARIANT, **SIGNED, **STRENGTH}
CENTER = {f"track-24-{key}": label for key, label in cp.t.CENTER_RULE.items()}
PHYSICAL = {**PRODUCT, **FACTORS, **REFITS, **CENTER}
MODELS = {
    "teacher": "120B teacher",
    INTACT: "Intact",
    BASE: "Four fitted projections",
    **ALL,
    **PHYSICAL,
}


def logic(rng, used):
    while True:
        names = rng.sample(NAMES, 4)
        key = tuple(sorted(names))
        if key not in used:
            break
    used.add(key)
    signs = [False, False, True, True]
    rng.shuffle(signs)
    while True:
        claims = rng.sample(list(itertools.combinations(names, 2)), 4)
        counts = {
            name: sum(
                (name in group) == positive
                for group, positive in zip(claims, signs, strict=True)
            )
            for name in names
        }
        if sorted(counts.values()) == [1, 2, 2, 3]:
            break
    for flip in (False, True):
        lines = " ".join(
            f"The holder is {'' if positive != flip else 'not '}one of [{', '.join(group)}]."
            for group, positive in zip(claims, signs, strict=True)
        )
        for n, word, verb in ((1, "one", "is"), (3, "three", "are")):
            prompt = f"One of {', '.join(names)} holds a key. Exactly {word} of these four statements {verb} true. {lines} Who holds it? Give only the name."
            (answer,) = [
                name
                for name, value in counts.items()
                if (4 - value if flip else value) == n
            ]
            yield prompt, answer


def riddle(rng, words):
    side = rng.choice(["first", "last"])
    ords = rng.sample(["second", "third"], 2)
    while True:
        a, b, c = ["".join(rng.sample(LETTERS, 4)) for _ in range(3)]
        extracted = [
            a[0 if side == "first" else -1],
            b[1 if ords[0] == "second" else 2],
            c[1 if ords[1] == "second" else 2],
        ]
        if len(set(extracted)) == len({a, b, c}) == 3 and not words & {a, b, c}:
            break
    words.update((a, b, c))
    ops = [f"the {k} letter of {v}." for k, v in zip(ords, [b, c], strict=True)]
    for flip in (0, 1):
        for swap in (0, 1):
            labels = ("tail", "middle")[:: 1 - 2 * swap]
            prompt = f"I have three letters. My head is the {side} letter of {a}. My {labels[0]} is {ops[flip]} My {labels[1]} is {ops[1 - flip]} What am I? Give only the three lowercase letters."
            i = flip ^ swap
            yield prompt, extracted[0] + extracted[2 - i] + extracted[1 + i]


@lru_cache(maxsize=1)
def panels():
    rng = random.Random(SEED)
    seen, words = set(), set()
    panels = {}
    for split, count in SIZES.items():
        cases = []
        for j in range(count):
            for domain, group in zip(
                DOMAINS, (logic(rng, seen), riddle(rng, words)), strict=True
            ):
                cases.extend(
                    Case(
                        f"{split}-{domain}-{j}-{ix // 2}-{ix % 2}",
                        domain,
                        prompt,
                        answer,
                    )
                    for ix, (prompt, answer) in enumerate(group)
                )
        panels[split] = tuple(cases)
    return panels


def validate_cases():
    items = panels()
    if digest(items) != TASKS:
        raise ValueError("Changed puzzle families")
    used = {
        q.prompt
        for group in [
            live.fresh(),
            repeat.panel()[0],
            fresh.panel()[0],
            live.questions(),
        ]
        for q in group
    }
    for split, qs in items.items():
        if len(qs) != SIZES[split] * 8 or len({q.prompt for q in qs} - used) != len(qs):
            raise ValueError("Overlapping questions")
        used.update(q.prompt for q in qs)
        for a, b, c, d in zip(*(qs[i::4] for i in range(4)), strict=True):
            if a.answer != d.answer or b.answer != c.answer or a.answer == b.answer:
                raise ValueError("Incorrect answer reversal")
    return items


def prompts(split):
    return live.pr.prompts(validate_cases()[split], [])


def validate(data):
    if data.keys() != TOKENS.keys():
        raise ValueError("Invalid splits")
    for split, ids in data.items():
        if digest((prompts(split), ids)) != TOKENS[split]:
            raise ValueError("Changed live inputs")
    return data


def inputs():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    live.pr.verified_inputs(tok)
    return {p: live.pr.tokenize(tok, prompts(p)) for p in SIZES}


def cached(split, mode):
    ids = validate(read(INPUTS))[split][mode]
    return dict(zip(prompts(split), ids, strict=True))


def marker(k, split="eval"):
    if (
        k not in MODELS
        or split not in ("train", "eval")
        or (split == "train" and k != "teacher")
    ):
        raise ValueError("Unknown deployment or training target")
    return ROOT / split / (k + ".json")


def spec(k, split="eval"):
    marker(k, split)
    qs = validate_cases()[split]
    req = prompts(split)
    ids = cached(split, "deliberating")
    if k in ALL:
        import rule_fit as f

        plan = {**z.spec(BASE), "role": k, "adapter": f.checked(k)["sha256"]}
        if k in rm.WORK_FILES:
            plan["work_signatures"] = 1
    else:
        plan = z.spec(k)
    return {
        **plan,
        "cases": digest(qs),
        "layouts": digest((live.GAME, [])),
        "inputs": digest((req, [ids[p] for p in req])),
        "rule_switch": TASKS,
        "split": split,
    }


def checked(k, split="eval"):
    qs = validate_cases()[split]
    record = read(marker(k, split))
    hits, _, _ = live.check_panel(record, spec(k, split), qs, [])
    if k in rm.WORK_FILES:
        import rule_work

        rule_work.verify_signatures(record)
    return record, hits


def run(k, split):
    kwargs = {}
    if k == "teacher" and split == "eval":
        import rule_direct
        from teach_large import LargeTeacher

        if not rule_direct.marker(k).exists():
            # Reuse the loaded teacher only between two independent evaluation calls.
            kwargs["teacher_engine"] = LargeTeacher(context=1536, memory_fraction=0.695)
    if k == INTACT:
        kwargs["model_path"] = cp.t.b.o.path(cp.t.b.SOURCE)
    elif k != "teacher":
        kwargs["model_path"] = cp.t.path(k if k in PHYSICAL else BASE)
        if k in ALL:
            import rule_fit as f

            kwargs["adapter"] = f.path(k)
    live.run_plan(
        marker(k, split),
        spec(k, split),
        panel_inputs=(validate_cases()[split], [], cached(split, "deliberating")),
        **kwargs,
    )
    checked(k, split)
    if "teacher_engine" in kwargs:
        rule_direct.run(k, teacher_engine=kwargs["teacher_engine"])


def prepare():
    from campaign import Work

    return Work(
        "rule-switch-inputs",
        INPUTS,
        ("./torch-run", "rule_switch.py", "inputs"),
        (live.INPUTS,),
    )


def trial(k, split="eval"):
    from campaign import Work

    deps = [INPUTS]
    if k == "teacher":
        cmd = ("./vllm-run", "memory_watch.py")
    else:
        deps.append(marker("teacher"))
        if k == BASE:
            deps.append(cp.w.DONE)
        if k in PHYSICAL:
            deps.extend([cp.t.receipt(k), marker(BASE)])
        if k in ALL:
            import rule_fit as f

            deps.extend([f.marker(k), marker(BASE)])
        cmd = ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
    return Work(
        f"rule-switch-{split}-{k}",
        marker(k, split),
        (*cmd, "rule_switch.py", k, split),
        tuple(deps),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=["inputs", *MODELS])
    cli.add_argument("split", nargs="?", default="eval")
    args = cli.parse_args()
    if args.role == "inputs":
        data = validate(inputs())
        write(INPUTS, data)
    else:
        run(args.role, args.split)
