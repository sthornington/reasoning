"""Build private teacher-forced tool requests and training controls for the final gate."""

import rule_time_gate as prior
from inquiry import write
from skills_probe import digest
from width_study import read

r = prior.r
ROOT = prior.ROOT / "shield"
DONE = ROOT / "training.json"


def job():
    from campaign import Work

    return Work(
        "rule-shield-inputs",
        DONE,
        ("./torch-run", "rule_shield_inputs.py"),
        (prior.DONE,),
    )


def material():
    import paired_stream as p

    demos = p.f.lessons()
    source = read(p.f.e.SNAPSHOT)
    return [p.f.rows(ex, source)[i] for i in (5, 6, 7) for ex in demos]


def config(rows):
    return {"version": 1, "prompts": digest(rows), "tokens": r.b.t.TOKENS}


def check(data):
    if len(data) != 136:
        raise ValueError("Missing demonstration")
    for i, (tokens, outputs) in enumerate(data):
        if (
            not 1 <= outputs <= 24
            or not outputs <= len(tokens) <= 1024
            or any(type(v) is not int or not 0 <= v < 131072 for v in tokens)
        ):
            raise ValueError("Incorrect prefix")
        if (i < 64 and outputs != 1) or (
            i >= 64 and (outputs == 1 or tokens[-outputs] != 1058)
        ):
            raise ValueError("Incorrect training position")
    if len({tuple(seq) for seq, _ in data}) != len(data):
        raise ValueError("Repeated example")


def checked():
    doc = read(DONE)
    if doc["config"] != config(material()) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Training inputs changed")
    check(doc["data"])
    return doc["data"]


def run():
    from transformers import AutoTokenizer

    import paired_stream as p

    live = r.b.m.r.live
    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    ids, (_, ends) = r.b.t.calibration(tok, "cpu")
    seqs = [v[: j + 1] for v, j in zip(ids.tolist(), ends[-136:].tolist(), strict=True)]
    rows = material()
    data = [[v, 1] for v in seqs[:64]]
    for q, seq in zip(rows, seqs[64:], strict=True):
        prefix, target = p.f.s.n.transfer.encode(tok, q)
        if seq != prefix or target[-1] != 2:
            raise ValueError("Mismatched training prefix")
        data.append([prefix + target[:-1], len(target)])
    check(data)
    ROOT.mkdir(parents=True, exist_ok=True)
    write(DONE, {"config": config(rows), "data": data, "digest": digest(data)})
    result = checked()
    print(
        "Verified positions",
        sum(n for _, n in result),
        max(len(p) for p, _ in result),
        [sum(n for _, n in result[i : i + 24]) for i in (64, 88, 112)],
    )


if __name__ == "__main__":
    run()
