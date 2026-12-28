"""Repeat matched first requests on the original dense checkpoints and teacher."""

import argparse

import capacity_order as order
from download import MODELS
from infer import Student, path_for
from inquiry import write
from skills_probe import digest
from teach_large import LargeTeacher
from width_study import read

ROLES = {
    "student": "Original 3B",
    "middle": "Original 8B",
    "dense": "Original 14B",
    "teacher": "120B teacher",
}
TOKENS = "adecad0abba82ba4e71dba7598f75b351295136e0cafc90ff83b54d124192db1"


def marker(role):
    if role not in ROLES:
        raise ValueError("Unknown checkpoint")
    return order.m.ROOT / "original-order" / (role + ".json")


def config(role):
    return {
        "version": 1,
        "source": list(MODELS[role]),
        "panel": order.PINNED,
        "tokens": TOKENS if role != "teacher" else "native",
        "batch": 24 if role == "teacher" else order.g.e.pr.BATCH,
        "limit": order.s.c.TOOLS["direct"],
    }


def generate(engine, role, cfg, prompts):
    if role != "teacher":
        actual = order.g.e.pr.tokenize(engine.tok, prompts)["direct"]
        if digest(actual) != TOKENS:
            raise ValueError("Input tokens changed")
    data = []
    for start in range(0, len(prompts), cfg["batch"]):
        group = prompts[start : start + cfg["batch"]]
        if role == "teacher":
            responses = engine.generate(group, cfg["limit"])
        else:
            traces = []
            responses = engine.generate(group, cfg["limit"], traces=traces)
            # Count EOS in the budget, as in the exported-file runner.
            responses = [
                (
                    engine.tok.decode(tokens, skip_special_tokens=False).strip(),
                    n + int(done),
                    done,
                )
                for tokens, (_, n, done) in zip(traces, responses, strict=True)
            ]
        if len(responses) != len(group):
            raise ValueError("Lost replies")
        data.extend([[text if done else "", n, done] for text, n, done in responses])
        print(role, len(data), flush=True)
    return data


def checked(role):
    doc = read(marker(role))
    if doc["config"] != config(role) or digest(doc["responses"]) != doc["digest"]:
        raise ValueError("Changed first responses")
    return order.outcomes(order.panel(), doc["responses"])


def run(role):
    cfg = config(role)
    rows = order.panel()
    engine = (
        LargeTeacher(context=1536, memory_fraction=0.695)
        if role == "teacher"
        else Student(role=role, direct=True)
    )
    data = generate(engine, role, cfg, [prompt for _, prompt in rows])
    if cfg != config(role) or not path_for(role).is_dir():
        raise ValueError("Checkpoint mismatch")
    order.counts(order.outcomes(rows, data))
    write(marker(role), {"config": cfg, "responses": data, "digest": digest(data)})
    print(role, dict(order.counts(checked(role))))


def jobs():
    from campaign import Work

    for role in ROLES:
        prefix = (
            ("./vllm-run", "memory_watch.py") if role == "teacher" else ("./torch-run",)
        )
        yield Work(
            "original-order-" + role,
            marker(role),
            (*prefix, "capacity_native.py", role),
            (order.marker(order.s.codes.CHOSEN), order.marker(order.s.codes.QUIET)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=ROLES)
    run(p.parse_args().role)
