"""Prepare verified, counterfactual lessons for reduced-depth deployment."""

import random

import compact_lora as tools
import rule_recover_map as m
import state_lessons as states
from inquiry import write
from skills_probe import digest
from width_study import read

STEPS = 44
DONE = m.ROOT / "lessons.json"
spans = m.inputs.spans
work = spans.fresh.work


def job():
    from campaign import Work

    return Work(
        "rule-recover-inputs",
        DONE,
        ("./torch-run", "rule_recover_lessons.py"),
        (m.inputs.DONE,),
    )


def material():
    cfg, epochs, _ = spans.training()
    commands = [step[:12] for step in tools.lessons(True)]
    basics = [rows for rows, _ in states.lessons()[:STEPS]]
    questions = {q.prompt for q in spans.fresh.fresh.panel()[0]}
    if len(commands) != STEPS or any(
        q in questions for group in basics for q, _, _ in group
    ):
        raise ValueError("Overlapping development panel")
    schedule = []
    rng = random.Random(m.SEED)
    for kind in ("logic", "riddle"):
        held = {
            epochs[0][i][0][0].rsplit("-", 2)[0] for i in spans.pairs(epochs[0], kind)
        }
        available = [
            i
            for i, pair in enumerate(epochs[0])
            if pair[0][0].startswith("train-" + kind + "-")
            and pair[0][0].rsplit("-", 2)[0] not in held
        ]
        order = []
        for j in range(len(epochs)):
            rng.shuffle(available)
            order.extend((j, i) for i in available)
        if len(order) < STEPS:
            raise ValueError("Insufficient independent teaching pairs")
        schedule.append(order[:STEPS])
    return (
        {
            "version": 1,
            "work": cfg,
            "actions": digest(commands),
            "states": digest(basics),
            "pairs": digest(schedule),
            "steps": STEPS,
        },
        commands,
        basics,
        epochs,
        schedule,
    )


def encode(tok, rec):
    cfg, commands, basics, epochs, schedule = rec
    texts = work.encoded(tok, epochs, work.VALID)
    if digest(texts) != cfg["work"]["tokenized"]:
        raise ValueError("Unexpected teacher pairs")
    states_encoded = states.encode(tok, [q for rows in basics for q in rows])
    result = []
    decoder = work.LocalDecoder(tok)
    for j in range(STEPS):
        actions = [m.nt.transfer.encode(tok, ex) for ex in commands[j]]
        reasoning = []
        for orders in schedule:
            a, b = orders[j]
            reasoning.extend(texts[a][b])
        for z, (prompt, trace, answer) in enumerate(states_encoded[j * 8 : j * 8 + 8]):
            target = trace + work.BOUNDARY + answer
            decoder.check(target, basics[j][z][2])
            reasoning.append((prompt, target))
        result.append(
            [[list(pair) for pair in group] for group in (actions, reasoning)]
        )
    return result


def validate(data, panel):
    reserved = {tuple(p) for group in panel for _, p, _ in group}
    if len(data) != STEPS:
        raise ValueError("Incomplete schedule")
    for step in data:
        if len(step) != 2 or any(len(g) != 12 for g in step):
            raise ValueError("Incomplete batch")
        for j, group in enumerate(step):
            for prompt, target in group:
                if (
                    len(prompt) < 4
                    or tuple(prompt) in reserved
                    or not 2 <= len(target) <= 100
                    or target[-1] != 2
                    or target.count(2) != 1
                    or len(prompt) + len(target) > 512
                    or any(
                        type(t) != int or not 0 <= t < 131072 for t in prompt + target
                    )
                ):
                    raise ValueError("Malformed or reused response")
                if not j:
                    if (
                        prompt[-4:] != [34, 35, 6566, 1058]
                        or 35 in target
                        or len(target) > 24
                    ):
                        raise ValueError("Unexpected command")
                elif prompt[-1] != 34 or work.split(target)[0] < 2:
                    raise ValueError("Missing calculation")
            if j:
                for a, b in zip(group[::2], group[1::2], strict=True):
                    if a[0] == b[0] or work.split(a[1])[1] == work.split(b[1])[1]:
                        raise ValueError("Broken counterfactual")


def checked(rebuild=False):
    doc = read(DONE)
    if (
        doc["digest"] != digest(doc["data"])
        or doc["config"]["steps"] != STEPS
        or (rebuild and doc["config"] != material()[0])
    ):
        raise ValueError("Changed training schedule")
    validate(doc["data"], read(m.inputs.DONE)["data"])
    return doc["data"]


def run():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        states.live.LAB / m.base.b.o.t.SOURCE / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    rec = material()
    data = encode(tok, rec)
    validate(data, m.inputs.checked())
    write(DONE, {"config": rec[0], "data": data, "digest": digest(data)})
    if checked() != data:
        raise ValueError("Lost lessons")
    print(
        "Verified demonstrations",
        len(data),
        sum(len(t) for step in data for g in step for _, t in g),
    )


if __name__ == "__main__":
    run()
