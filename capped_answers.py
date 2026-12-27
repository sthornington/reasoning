"""Separate the effect of brief deliberation from reserving a final answer field."""

from host_snapshot import fingerprint
from infer import final_text, path_for
from inquiry import write
from portable_reasoning import PINNED, TOKENS, cached
from reasoning_guard import BATCH, DIRECT, ROOT, questions, validate
from relay_study import source
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import SEEDS, read

NAME = source(SEEDS[0])
DEST = ROOT / NAME / "capped.json"
PLANS = (0, 192)
LIMIT = 24
END = [35, 6566, 1058]


def info():
    return {
        "student": read(LAB / NAME / "export.json")["digest"],
        "input": PINNED,
        "caps": list(PLANS),
        "suffix": END,
        "questions": digest(questions()),
        "limit": LIMIT,
        "batch": BATCH,
    }


def valid(data, partial=False):
    if data["meta"] != info():
        raise ValueError("Changed answer budget")
    qs = questions()
    if len(data["rows"]) > len(qs) or (not partial and len(data["rows"]) != len(qs)):
        raise ValueError("Partial answers")
    for q, r in zip(qs, data["rows"]):
        if q.uid != r["uid"] or len(r["arms"]) != len(PLANS):
            raise ValueError("Changed answer order")
        for cap, trial in zip(PLANS, r["arms"], strict=True):
            if (
                not 0 <= trial["prefix"] <= cap
                or not 1 <= trial["tokens"] <= LIMIT
                or (cap and not trial["prefix"])
                or (trial["stop"] == "cap" and trial["prefix"] != cap)
                or (trial["outcome"] == "cut" and trial["tokens"] != LIMIT)
                or trial["stop"]
                not in (("skip",) if cap == 0 else ("eos", "closed", "cap"))
                or trial["outcome"] not in ("right", "wrong", "empty", "cut")
            ):
                raise ValueError("Invalid response accounting")
    return data


def segment(ids, stops):
    for j, v in enumerate(ids):
        if v in stops:
            return ids[:j], stops[v], j + 1
    return ids, "cap", len(ids)


def generate(engine, rows, n, stops):
    import torch

    w = max(map(len, rows))
    inputs = torch.tensor(
        [[engine.tok.pad_token_id] * (w - len(x)) + x for x in rows], device="cuda"
    )
    mask = torch.tensor(
        [[0] * (w - len(x)) + [1] * len(x) for x in rows], device="cuda"
    )
    with torch.inference_mode():
        out = engine.model.generate(
            input_ids=inputs,
            attention_mask=mask,
            do_sample=False,
            max_new_tokens=n,
            pad_token_id=engine.tok.pad_token_id,
            eos_token_id=list(stops),
        )
    return [segment(r, stops) for r in out[:, w:].tolist()]


def attempt(engine, block, prompts, cap):
    # Never serialize the intermediate generation, raw tokens or the answer.
    parts = (
        generate(engine, prompts, cap, {2: "eos", 35: "closed"})
        if cap
        else [([], "skip", 0)] * len(prompts)
    )
    requests = [x + part[0] + END for x, part in zip(prompts, parts, strict=True)]
    final = generate(engine, requests, LIMIT, {2: "eos"})
    rows = []
    for q, (_, stop, length), (tokens, reason, n) in zip(
        block, parts, final, strict=True
    ):
        text = final_text(engine.tok.decode(tokens, skip_special_tokens=False)).strip()
        result = (
            "cut"
            if reason == "cap"
            else "empty"
            if not text
            else "right"
            if text.casefold() == q.answer.casefold()
            else "wrong"
        )
        rows.append({"prefix": length, "stop": stop, "tokens": n, "outcome": result})
    return rows


def run():
    from extended_study import configure

    engine, fp = load_checked(NAME)
    if fp != info()["student"]:
        raise ValueError("Wrong student")
    configure(engine)
    if (
        engine.tok.eos_token_id != 2
        or engine.tok.encode("[/THINK]Response:", add_special_tokens=False) != END
    ):
        raise ValueError("Incompatible native ending")
    prompts = cached()["deliberating"]
    pending = DEST.with_suffix(".partial")
    data = (
        valid(read(pending), True)
        if pending.is_file()
        else {"meta": info(), "rows": []}
    )
    qs = questions()
    for start in range(len(data["rows"]), len(qs), BATCH):
        block = qs[start : start + BATCH]
        ids = [prompts[DIRECT, q.prompt] for q in block]
        arms = [attempt(engine, block, ids, cap) for cap in PLANS]
        for q, records in zip(block, zip(*arms, strict=True), strict=True):
            data["rows"].append({"uid": q.uid, "arms": records})
        write(pending, data)
        print("Reserved response", len(data["rows"]), flush=True)
    valid(data)
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Changed weights")
    pending.replace(DEST)


def job():
    from campaign import Work

    return Work(
        "reserved-response-" + NAME,
        DEST,
        ("./torch-run", "capped_answers.py"),
        (ROOT / NAME / "complete.json", TOKENS),
    )


def results():
    from followups import row
    from reasoning_guard_report import TITLES
    from teacher_report import paired_questions

    if not DEST.is_file():
        return []
    rows = valid(read(DEST))["rows"]

    def reference(n, mode):
        fp = path_for("teacher").name if n == "teacher" else info()["student"]
        _, pairs, groups = validate(read(ROOT / n / (mode + ".json")), fp, mode)
        return {k for k, v in pairs.items() if v}, groups

    direct, groups = reference(NAME, "direct")
    long, _ = reference(NAME, "deliberating")
    teacher, _ = reference("teacher", "deliberating")
    overview = []
    detail = []
    qs = questions()
    for index, cap in enumerate(PLANS):
        trials = [r["arms"][index] for r in rows]
        pairs, _ = paired_questions(
            qs,
            {q.uid: t["outcome"] == "right" for q, t in zip(qs, trials, strict=True)},
        )
        hits = {k for k, v in pairs.items() if v}
        if index == 0:
            zero = hits
        overview.append(
            row(
                cap,
                *(
                    sum(r["stop"] == key for r in trials)
                    for key in ("closed", "eos", "cap")
                ),
                *(
                    sum(r["outcome"] == key for r in trials)
                    for key in ("right", "wrong", "empty", "cut")
                ),
                len(hits),
                len(teacher - hits),
                len(hits - zero),
                len(zero - hits),
                sum(t["prefix"] + t["tokens"] for t in trials),
            )
        )
        for k, group in groups.items():
            subset = set(group)
            detail.append(
                row(
                    cap,
                    TITLES[k],
                    *(
                        len(s & subset)
                        for s in (
                            direct,
                            long,
                            hits,
                            teacher - hits,
                            hits - direct,
                            direct - hits,
                        )
                    ),
                )
            )
    return [
        "### Does a reserved final answer help?",
        "",
        "Rerun the 224 unaided questions on the starting 2.45B transplant. Use the long-mode instructions in both conditions. Allow up to 192 tokens or skip deliberation. Stop the first pass at the closing delimiter, end token or cap. Supply the same native closing delimiter and answer prefix in each case. Then allow 24 tokens of unrestricted generation. This changes the response protocol and repeats work during prefill. These scores are separate from the original comparisons. The games are excluded.",
        "",
        "Closed, End and Limit describe the first pass. Right, Wrong, Empty and Cut describe the final answer. Tokens count generated tokens including stops in both passes. Lost counts complete pairs missed against the deliberating teacher. Gains and losses compare the two reserved-answer settings.",
        "",
        "| Cap | Closed | End | Limit | Right | Wrong | Empty | Cut | Pairs | Lost | Gained vs zero | Lost vs zero | Tokens |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *overview,
        "",
        "| Cap | Skill | Original direct | Original long | Reserved | Lost to teacher | Gained vs direct | Lost vs direct |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
        *detail,
        "",
    ]


if __name__ == "__main__":
    run()
