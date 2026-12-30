"""Lock a conditional logic transfer test and score a live teacher on whole problems."""

import math
import secrets
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import dense_fresh as f
import dense_partial_cases as gen
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

p, b, c, live = f.p, f.b, f.c, f.live
ROOT = p.ROOT / "partial"
LOCK, INPUTS, TEACHER = (ROOT / n for n in ("lock.json", "tokens.json", "teacher.json"))
K, ARM = b.K, b.DUAL
N = 96
BLOCK = 12
RANK = 8


@lru_cache(maxsize=4)
def samples(seed):
    qs = gen.generate(seed)
    if (
        Counter(q.split for q in qs) != gen.SPLITS
        or len(qs) != 224
        or any(q.system != live.DIRECT for q in qs)
        or {q.split for q in qs[:N]} != {"fit"}
    ):
        raise ValueError("Unexpected partition")
    for j in range(0, 192, 6):
        a, z, x, m, n, y = qs[j : j + 6]
        if (
            [q.prefix for q in qs[j : j + 6]] != list("ABCABC")
            or [q.suffix for q in qs[j : j + 6]] != ["flip"] * 3 + ["stable"] * 3
            or a.answer != x.answer
            or m.answer != n.answer
            or m.answer != y.answer
            or len({a.answer, z.answer, m.answer}) != 3
            or len({(q.group, q.split) for q in qs[j : j + 6]}) != 1
        ):
            raise ValueError("Missing control")
    return qs


def plan(seed):
    cases = samples(seed)
    starting = read(f.reference(K, ARM))["config"]
    return {
        "generator": checksum(Path(gen.__file__)),
        "driver": checksum(Path(__file__)),
        "seed": seed,
        "cases": digest(cases),
        "teacher": live.spec("teacher", "ordinary")["model"],
        "student": {n: starting[n] for n in ("model", "adapter")},
        "budget": 768,
        "site": BLOCK,
        "rank": RANK,
        "native": p.built(),
    }


def lock(file=LOCK):
    rec = read(file)
    if rec["data"] != plan(rec["data"]["seed"]) or rec["digest"] != digest(rec["data"]):
        raise ValueError("Changed registration")
    return rec


def reserve():
    if LOCK.exists():
        return lock()
    ROOT.mkdir(parents=True, exist_ok=True)
    old = f.excluded() | {q.prompt for q in f.dataset()[0][0]}
    for _ in range(16):
        seed = secrets.randbits(52)
        try:
            cases = samples(seed)
        except ValueError:
            continue
        if any(q.prompt in old for q in cases):
            continue
        cfg = plan(seed)
        temp = LOCK.with_suffix(".pending")
        write(temp, {"data": cfg, "digest": digest(cfg)})
        lock(temp)
        temp.replace(LOCK)
        return lock()
    raise ValueError("No independent case panel")


def token_rows(qs):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    live.pr.verified_inputs(tok)
    ps = [(q.system, q.prompt) for q in qs]
    native = live.pr.tokenize(tok, ps)
    advice = "\n\n" + (live.pr.path_for("student") / "SYSTEM_PROMPT.txt").read_text()
    out = []
    for q, tokens in zip(qs, native["deliberating"], strict=True):
        text = tok.apply_chat_template(
            [
                {"role": "system", "content": q.system + advice},
                {"role": "user", "content": q.prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        if text.count(q.prompt) != 1 or q.prompt[q.boundary - 1] != ".":
            raise ValueError("Missing clause boundary")
        prefix = tok.encode(
            text[: text.index(q.prompt) + q.boundary], add_special_tokens=False
        )
        if prefix != tokens[: len(prefix)] or not tok.decode(prefix).endswith(
            q.prompt[: q.boundary]
        ):
            raise ValueError("Boundary is not token-aligned")
        answer = tok.encode(" " + q.answer, add_special_tokens=False) + [
            tok.eos_token_id
        ]
        if tok.decode(answer[:-1]).strip() != q.answer:
            raise ValueError("Failed name round trip")
        out.append([tokens, len(prefix) - 1, answer])
    return out


def validate(qs, rows):
    if len(rows) != 224 or len({tuple(x) for x, _, _ in rows}) != 224:
        raise ValueError("Missing unique problems")
    parent = {}
    for q, (tokens, index, answer) in zip(qs, rows, strict=True):
        if not (
            0 < index < len(tokens) - 2 < 512
            and tokens[-1] == 34
            and len(answer) > 1
            and answer[-1] == 2
            and all(type(j) == int and 0 <= j < 131072 for j in tokens + answer)
        ):
            raise ValueError("Bad tokenization")
        if q.split == "negation":
            continue
        key = (q.group, q.prefix)
        value = tokens[: index + 1]
        if parent.setdefault(key, value) != value:
            raise ValueError("Ending altered donor prefix")
    if len(parent) != 72 or len({tuple(v) for v in parent.values()}) != 72:
        raise ValueError("Ambiguous prefixes")


def study(file=INPUTS):
    spec = lock()
    qs = samples(spec["data"]["seed"])
    rows = c.load(file, {"lock": spec["digest"]})
    validate(qs, rows)
    return qs, rows, spec


def prepare():
    spec = reserve()
    if not INPUTS.exists():
        qs = samples(spec["data"]["seed"])
        rows = token_rows(qs)
        c.save(INPUTS, {"lock": spec["digest"]}, rows, study)
    qs, rows, _ = study()
    print(
        "Verified logic groups",
        dict(Counter(q.split for q in qs)),
        "max length",
        max(len(x) for x, _, _ in rows),
        flush=True,
    )


def teacher_plan(spec):
    cfg = live.spec("teacher", "ordinary")
    if (
        cfg["model"] != spec["data"]["teacher"]
        or cfg["budget"] != 768
        or cfg["batch"] != 24
    ):
        raise ValueError("Teacher drift")
    cfg.update(
        cases=spec["data"]["cases"],
        inputs=read(INPUTS)["digest"],
        layouts=digest([]),
        lock=spec["digest"],
    )
    return cfg


def teacher(panel=None, file=TEACHER):
    qs, _, spec = panel or study()
    data = c.load(file, teacher_plan(spec))
    if len(data["rows"]) != len(qs):
        raise ValueError("Incomplete responses")
    items = []
    for time, batch in data["calls"]:
        if not 0 < time < math.inf or not 0 < len(batch) <= 24:
            raise ValueError("Invalid batch")
        items.extend(batch)
    hits = []
    for q, r, (n, state) in zip(qs, data["rows"], items, strict=True):
        uid, pred, length, done = r
        if (
            uid != q.uid
            or state != "native"
            or n != length
            or not 1 <= n <= 768
            or type(done) != bool
            or (not done and pred)
        ):
            raise ValueError("Invalid response")
        hits.append(done and pred.casefold() == q.answer.casefold())
    return hits


def evaluate():
    panel = study()
    if TEACHER.exists():
        return teacher(panel)
    qs, _, spec = panel
    cfg = teacher_plan(spec)
    part = TEACHER.with_suffix(".progress")
    data = c.load(part, cfg) if part.is_file() else {"rows": [], "calls": []}
    seen = len(data["rows"])
    if [r[0] for r in data["rows"]] != [q.uid for q in qs[:seen]] or (
        seen < len(qs) and seen % 24
    ):
        raise ValueError("Wrong continuation")
    with live.runner(cfg) as batch:
        engine = live.Timed(batch, 24, data["calls"])
        for j in range(seen, len(qs), 24):
            group = qs[j : j + 24]
            replies = engine.generate([(q.system, q.prompt) for q in group], 768)
            for q, (text, n, done) in zip(group, replies, strict=True):
                data["rows"].append([q.uid, text.strip() if done else "", n, done])
            c.save(part, cfg, data, lambda z: c.load(z, cfg))
            print("Recorded teacher logic", len(data["rows"]), flush=True)
    hits = teacher(study(), part)
    part.replace(TEACHER)
    print("Verified teacher answers", sum(hits), "fit", sum(hits[:N]), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "partial-prepare",
        INPUTS,
        ("./torch-run", "dense_partial.py", "prepare"),
        (p.READY, f.INPUTS, f.reference(K, ARM)),
    )
    yield Work(
        "partial-120b",
        TEACHER,
        ("./vllm-run", "memory_watch.py", "dense_partial.py", "teacher"),
        (INPUTS, LOCK),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"prepare": prepare, "teacher": evaluate}[sys.argv[1]]()
