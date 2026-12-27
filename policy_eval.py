"""Score unrestricted generations on frozen tool states and conditional continuations."""

import argparse

from evidence_policy import LIMIT, ROOT, RULE, TESTS, cases, protocol, rollup
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from width_study import read


def evaluate(engine, name, identity):
    folder = ROOT / name
    metadata = {"model": identity, "limit": LIMIT}
    for tag in TESTS:
        path = folder / f"{tag}.json"
        meta = {**metadata, "protocol": protocol(tag)}
        if not path.exists():
            questions = cases(tag)
            rows = []
            for i in range(0, len(questions), 48):
                group = questions[i : i + 48]
                answers = engine.generate([(RULE, q.user) for q in group], LIMIT)
                for q, (text, length, done) in zip(group, answers, strict=True):
                    rows.append(
                        {
                            "uid": q.uid,
                            "text": text if done else "",
                            "tokens": length,
                            "done": done,
                        }
                    )
            write(path, {**meta, "rows": rows})
        data = read(path)
        if any(data[k] != v for k, v in meta.items()):
            raise ValueError("Policy evaluation changed")
        counts = rollup(tag, data["rows"])
        print(name, tag, {k: sum(v.values()) for k, v in counts.items()}, flush=True)
    if name != "teacher" and identity != fingerprint(engine.model):
        raise RuntimeError("Weights changed during evaluation")
    if name.startswith(("policy_", "compact_")):
        from subtraction import EVAL, tasks
        from width_eval import evaluate_exact, screen
        from width_study import ROOT as WIDTH

        if not (WIDTH / name / "screen.json").exists():
            screen(name, (engine, identity))
        if read(WIDTH / name / "screen.json")["digest"] != identity:
            raise RuntimeError("Wrong retention checks")
        for tag in EVAL:
            evaluate_exact(engine, tasks(tag), folder / f"hike-{tag}.json")
        if fingerprint(engine.model) != identity:
            raise RuntimeError("Retention checks changed weights")
    write(folder / "complete.json", metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    name = p.parse_args().model
    engine, identity = load_checked(name)
    evaluate(engine, name, identity)
