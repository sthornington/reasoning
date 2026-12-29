"""Replay a budgeted end to the same GGUF generation, retaining only final predictions."""

import time

from capped_answers import END, LIMIT
from cognition import DIRECT
from followups import row
from inquiry import write
from reasoning_guard import MODES, ROOT, expected_id, questions, validate
from skills_probe import digest
from teacher_report import paired_questions, scores
from width_study import read

CAP = MODES["deliberating"] - LIMIT - len(END)
FMT = "Q4_K_M"


def variants():
    from closing_edit import SOURCE
    from depth_fit import label
    from matched_width import candidates as matched
    from route_parent import SEED, candidates
    from trace_deploy import deployed

    return {
        SOURCE: "Relabeled 2.45B",
        label(SEED, "base"): "Starting 2.45B",
        **candidates(SEED),
        **matched(),
        **deployed(),
    }


def split(tokens, cap=CAP):
    if type(cap) is not int or not 1 <= cap <= CAP:
        raise ValueError("Invalid work allowance")
    first = tokens[:cap]
    if 35 in first:
        return "closed", []
    if first[-1:] == [2]:
        return "early", first[:-1]
    if len(first) != cap:
        raise ValueError("Unexpected short reply without EOS")
    return "limit", first


class Branches:
    """Only question continuations are buffered. Never save a working prefix."""

    def __init__(self, capture=None):
        self.capture = capture
        self.extra_seconds = 0.0
        self.lookup = {(DIRECT, q.prompt): q.uid for q in questions()}
        self.states = {}

    def add(self, prompt, ids):
        uid = self.lookup.get(prompt)
        if uid is not None:
            if uid in self.states:
                raise ValueError("Duplicate reasoning question")
            self.states[uid] = split(ids)
            if self.capture is not None:
                self.capture.add(uid, ids)

    def replay(self, engine, control, model, dest):
        from portable_reasoning import Portable

        qs = questions()
        validate(control, model, "deliberating")
        if set(self.states) != {q.uid for q in qs}:
            # A resumed native panel may lack earlier working prefixes.
            self.states.clear()
            if self.capture is not None:
                self.capture.clear()
            return False
        direct = Portable(engine.client, engine.slots, "direct")
        base = {r["uid"]: r for r in control["rows"]}
        changed = [q for q in qs if self.states[q.uid][0] != "closed"]
        answers = {}
        for i in range(0, len(changed), engine.slots):
            batch = changed[i : i + engine.slots]
            requests = [
                engine.ids[DIRECT, q.prompt] + self.states[q.uid][1] + END
                for q in batch
            ]
            responses = direct.complete(requests, LIMIT)
            for q, r in zip(batch, responses, strict=True):
                text, _, finished = direct.decode(r, LIMIT)
                answers[q.uid] = (text if finished else "", finished, len(r["tokens"]))
        out = []
        for q in qs:
            key = q.uid
            state, prefix = self.states[key]
            if state == "closed":
                out.append({**base[key], "branch": state})
                continue
            pred, finished, length = answers[key]
            # Count a sampled early EOS even though it is not fed back.
            used = len(prefix) + int(state == "early") + len(END) + length
            out.append(
                {
                    "uid": key,
                    "domain": q.domain,
                    "done": finished,
                    "pred": pred,
                    "length": used,
                    "correct": finished and pred.casefold() == q.answer.casefold(),
                    "branch": state,
                }
            )
        result = {
            "model": model,
            "digest": digest(qs),
            "reference": digest(control),
            "cap": CAP,
            "suffix": END,
            "limit": LIMIT,
            "rows": out,
        }
        checked(result, control, model)
        write(dest, result)
        self.states.clear()
        if self.capture is not None:
            start = time.monotonic()
            self.capture.replay(
                engine, direct, control, model, dest.with_name("work-curve.json")
            )
            self.extra_seconds = time.monotonic() - start
        return True


def checked(data, control, fp):
    baseline, pairs, _ = validate(control, fp, "deliberating")
    if (
        data["reference"] != digest(control)
        or data["model"] != fp
        or (data["cap"], data["suffix"], data["limit"]) != (CAP, END, LIMIT)
    ):
        raise ValueError("Changed continuation protocol")
    rows = data["rows"]
    for r, x in zip(rows, control["rows"], strict=True):
        branch = r["branch"]
        if (
            r["uid"] != x["uid"]
            or branch not in ("closed", "early", "limit")
            or type(r["done"]) is not bool
            or not 0 < r["length"] <= MODES["deliberating"]
            or (not r["done"] and r["pred"])
        ):
            raise ValueError("Bad continuation state")
        if branch == "closed":
            if r != {**x, "branch": "closed"}:
                raise ValueError("Changed natural answer")
            continue
        if branch == "early" and (not x["done"] or x["pred"] or x["length"] >= CAP):
            raise ValueError("Incorrect early ending")
        if branch == "limit" and x["length"] < CAP:
            raise ValueError("Incorrect cap")
        raw = x["length"] + 1 if branch == "early" else CAP
        used = r["length"] - len(END) - raw
        if not 1 <= used <= LIMIT or (not r["done"] and used != LIMIT):
            raise ValueError("Wrong response budget")
    hits = scores(data, questions())
    paired, groups = paired_questions(questions(), hits)
    return baseline, pairs, hits, paired, groups


def compression(replayed, teacher):
    from condition_report import interval
    from trace_deploy import MODELS, deployed

    if MODELS["source"] not in replayed:
        return []
    reference = {k for k, v in teacher.items() if v}
    original, size = replayed[MODELS["source"]]
    results = []
    for label, title in deployed().items():
        if label not in replayed:
            continue
        smaller, cost = replayed[label]
        if (original | smaller) - teacher.keys():
            raise ValueError("Inconsistent question sets")
        changes = [100 * (int(k in smaller) - int(k in original)) for k in teacher]
        results.append(
            row(
                title,
                f"{cost:,}",
                f"{100 * (1 - cost / size):.2f}%",
                len(original & smaller),
                len(original - smaller),
                len(smaller - original),
                len(reference & (original - smaller)),
                len(reference & (smaller - original)),
                interval(changes) if any(changes) else "No differences observed",
            )
        )
    if not results:
        return []
    return [
        "### Which pairs did compression lose under the same offline deadline?",
        "",
        f"The 3.22B source occupied {size:,} bytes and solved {len(original)} pairs under replay. For each smaller export we match the same questions with the same replay policy. Teacher losses and gains restrict those changes to the {len(reference)} pairs solved by the 120B model. The exploratory 95% interval resamples all {len(teacher)} pairs 2,000 times, measuring the change in percentage points.",
        "",
        "| File | Bytes | Saved | Kept | Lost | New | Teacher losses | Teacher gains | 95% interval, pp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
    ]


def report():
    import portable_reasoning as pr
    from reasoning_guard_report import TITLES

    rows = []
    skill = []
    replayed = {}
    for name, title in variants().items():
        folder = pr.destination(name, FMT, False)
        file = folder / "reserved.json"
        if not (folder / "deliberating-complete.json").exists() or not file.exists():
            continue
        ctrl, info = pr.checked(name, FMT, "deliberating")
        data = read(file)
        a, b, h, p, g = checked(data, ctrl, info["spec"]["weights"]["sha256"])
        _, teacher, _ = validate(
            read(ROOT / "teacher/deliberating.json"),
            expected_id("teacher"),
            "deliberating",
        )
        sets = [{k for k, v in d.items() if v} for d in (b, p, teacher)]
        old, new, ref = sets
        replayed[name] = (new, info["spec"]["weights"]["bytes"])
        counts = [
            sum(q["branch"] == k for q in data["rows"])
            for k in ("closed", "early", "limit")
        ]
        rows.append(
            row(
                title,
                *counts,
                sum(a.values()),
                sum(h.values()),
                len(old),
                len(new),
                len(old - new),
                len(new - old),
                len(ref - new),
            )
        )
        for k, group in g.items():
            ids = set(group)
            skill.append(
                row(
                    title,
                    TITLES[k],
                    len(old & ids),
                    len(new & ids),
                    len(ids & ref - new),
                )
            )
    if not rows:
        return []
    return [
        "### Can the same unfinished work support a final answer?",
        "",
        "This is an offline diagnostic on Q4 questions. After scoring the unchanged run, branch from its first 741 generated tokens or the earlier end of generation. Keep every naturally closed response unchanged. Otherwise insert three native response markers and allow 24 final tokens. Count an early end token against the budget. Each branch fits within 768 tokens. Running both versions also repeats prompt processing, so this comparison cannot measure deployment speed. Games are excluded.",
        "",
        "| Model | Natural close | Early end | At limit | Original /224 | Replay /224 | Pairs before | After | Lost | Gained | Teacher pairs missed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "| Model | Capability | Before /16 | After /16 | Teacher pairs missed |",
        "|---|---|---:|---:|---:|",
        *skill,
        "",
        *compression(replayed, teacher),
    ]
