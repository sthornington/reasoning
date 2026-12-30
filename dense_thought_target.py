"""Compare independent deliberation to immediate choices. Reprobe only training states."""

import math
import os
from pathlib import Path
from time import monotonic

import dense_predict_teacher as a
from binding_portable import checksum
from infer import final_text
from skills_probe import digest
from width_study import read

c, t, s, study = a.c, a.t, a.s, a.study
ROOT = c.ROOT / "deliberation"
DONE = ROOT / "teacher.json"
TRAIN = t.FIT
ORDER = (*c.NEW, TRAIN)
BUDGET = 768
CLOSE = 13
PREFIX = [6566, 1058]


def marker(k):
    if k not in ORDER:
        raise ValueError("Unexpected question set")
    return ROOT / (k + ".json")


def cases():
    return {**c.cases(), TRAIN: t.panels()[TRAIN]}


def config():
    return {
        "driver": checksum(Path(__file__)),
        "instrument": a.config(),
        "immediate": read(a.DONE)["digest"],
        "training": read(t.marker(TRAIN))["digest"],
        "budget": BUDGET,
        "context": 1536,
        "batch": s.BATCH,
        "ending": [CLOSE, *PREFIX],
    }


def boundary(prompt, generated):
    # Place the measurement before any final-answer text.
    if (
        not 1 <= len(generated) <= BUDGET
        or not prompt
        or len(prompt) > 192
        or CLOSE in prompt
    ):
        raise ValueError("Invalid work prefix")
    closed = CLOSE in generated
    work = generated[: generated.index(CLOSE)] if closed else generated
    return [*prompt, *work, CLOSE, *PREFIX], closed


def slices(prompts):
    total = start = 0
    for i, prompt in enumerate(prompts):
        if not 1 <= len(prompt) < 1536:
            raise ValueError("Bad prefill")
        if total + len(prompt) > 2800 or i - start == s.BATCH:
            yield slice(start, i)
            start, total = i, 0
        total += len(prompt)
    if total:
        yield slice(start, len(prompts))


def produce(engine, items):
    from vllm import SamplingParams

    tok = engine.tok
    if tok.encode("</think>", add_special_tokens=False) != [CLOSE]:
        raise ValueError("Unexpected work delimiter")
    prompts = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": t.c.SYSTEM},
                {"role": "user", "content": q.prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        for q in items
    ]
    outputs = engine.model.generate(
        prompts,
        SamplingParams(temperature=0, max_tokens=BUDGET, skip_special_tokens=False),
        use_tqdm=False,
    )
    rows, contexts = [], []
    for raw, out in zip(prompts, outputs, strict=True):
        prompt = list(out.prompt_token_ids)
        if (
            tok.decode(prompt, skip_special_tokens=False).endswith(raw) is False
            or len(out.outputs) != 1
        ):
            raise ValueError("Changed question or generation")
        reply = out.outputs[0]
        ids = list(reply.token_ids)
        context, closed = boundary(prompt, ids)
        done = reply.finish_reason == "stop"
        value = final_text("<think>" + reply.text.rstrip().removesuffix(tok.eos_token))
        answer = value if done and closed and value in ("YES", "NO") else ""
        rows.append([answer, len(ids), done, closed])
        contexts.append(context)
    return rows, contexts


def replay(engine, contexts, basis, reverse):
    import numpy as np

    out = {k: [] for k in a.MODES}
    captures = []
    parts = list(slices(contexts))
    for ix in parts:
        scores, h = s.measure(engine, contexts[ix], s.OPEN, None, None)
        captures.append(h[:, s.LAYERS.index(t.SITE)])
        out[s.OPEN].extend(scores)
    states = np.concatenate(captures)
    changes = t.parts(states.astype("d"), basis)
    for k in (t.RANDOM, t.CORE) if reverse else (t.CORE, t.RANDOM):
        for ix in parts:
            out[k].extend(t.subtract(engine, contexts[ix], changes[k][ix]))
    for ix in parts:
        out[s.REPLAY].extend(s.measure(engine, contexts[ix], s.REPLAY, None, None)[0])
    return out, states


def validate(data, k):
    if (
        len(data["rows"]) != t.p.N
        or data["name"] != k
        or not 0 < data["seconds"] < 1e6
        or any(
            type(done) is not bool
            or type(closed) is not bool
            or type(n) is not int
            or not 1 <= n <= BUDGET
            or value not in ("YES", "NO", "")
            or value
            and not (done and closed)
            for value, n, done, closed in data["rows"]
        )
    ):
        raise ValueError("Bad independent replies")
    if k == TRAIN:
        if len(data["runs"]) != 2 or any(
            set(run) != set(a.MODES)
            or any(
                len(z) != t.p.N or not all(map(math.isfinite, z)) for z in run.values()
            )
            for run in data["runs"]
        ):
            raise ValueError("Incomplete work comparison")
    elif "runs" in data or "sha256" in data:
        raise ValueError("Test activations should not be retained")
    return data


def checked(cfg, k, file=None):
    data = validate(study.load(file or marker(k), cfg), k)
    if k == TRAIN:
        raw = marker(k).with_suffix(".bin")
        if raw.stat().st_size != 2 * t.p.N * s.D * 4 or checksum(raw) != data["sha256"]:
            raise ValueError("Changed calibration states")
    return data


def collect(engine, k, items, cfg):
    import numpy as np

    start = monotonic()
    rows, states = [], []
    runs = [{name: [] for name in a.MODES} for _ in range(2)]
    basis = t.frame() if k == TRAIN else None
    for i in range(0, len(items), s.BATCH):
        answers, contexts = produce(engine, items[i : i + s.BATCH])
        rows.extend(answers)
        if k == TRAIN:
            pair = []
            for j, run in enumerate(runs):
                scores, h = replay(engine, contexts, basis, bool(j))
                for key, z in scores.items():
                    run[key].extend(z)
                pair.append(h)
            states.append(np.stack(pair))
        print("Deliberation", k, len(rows), flush=True)
    data = {
        "name": k,
        "rows": rows,
        "seconds": monotonic() - start,
        "prompts": digest([q.prompt for q in items]),
    }
    if k == TRAIN:
        raw = marker(k).with_suffix(".bin")
        np.concatenate(states, axis=1).astype("<f4").tofile(raw)
        data.update(runs=runs, sha256=checksum(raw))
    study.save(marker(k), cfg, data, lambda tmp: checked(cfg, k, tmp))


def complete(file=DONE):
    cfg = config()
    data = study.load(file, cfg)
    for k, items in cases().items():
        if checked(cfg, k)["prompts"] != digest([q.prompt for q in items]):
            raise ValueError("Changed questions")
    if data != {k: read(marker(k))["digest"] for k in ORDER}:
        raise ValueError("Changed measurements")
    return data


def run():
    if DONE.exists():
        return complete()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    ROOT.mkdir(parents=True, exist_ok=True)
    a.complete()
    cfg = config()
    engine = None
    for k, items in cases().items():
        if marker(k).exists():
            checked(cfg, k)
            continue
        if engine is None:
            from teach_large import LargeTeacher

            engine = LargeTeacher(context=1536, memory_fraction=0.695, residuals=True)
        collect(engine, k, items, cfg)
    study.save(DONE, cfg, {k: read(marker(k))["digest"] for k in ORDER}, complete)


def job():
    from campaign import Work

    return Work(
        "predict-deliberation",
        DONE,
        ("./vllm-run", "memory_watch.py", "dense_thought_target.py"),
        (a.DONE, t.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
