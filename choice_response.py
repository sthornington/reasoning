"""Does a one-token task selector change which frozen response the fit follows?"""

import math

import rule_choice as c
from inquiry import write
from skills_probe import digest
from width_study import read

b = c.b
DONE = c.ROOT / "response.json"


def config():
    return {
        **b.config(),
        "choice": 1,
        "cases": c.CASES,
        "tokens": c.TOKENS,
        "files": b.checked()["files"],
        "batch_choice": 24,
    }


def measure(xs, donors, files):
    import torch

    def response(params):
        return torch.cat(
            [
                x.double() @ a.double().T @ v.double().T
                for x, (a, v) in zip(xs, params, strict=True)
            ],
            1,
        )

    tool, puzzle = map(response, donors)
    diff = tool - puzzle
    total = diff.square().sum(1)
    if len(total) % 2 or not (total > 0).all():
        raise ValueError("Unpaired rows or indistinguishable donors")
    result = {}
    for k, params in files.items():
        vector = response(params) - puzzle
        projection = (vector * diff).sum(1) / total
        vector[::2] -= diff[::2]
        error = vector.square().sum(1) / total
        result[k] = torch.stack([projection, error], 1).tolist()
    return result


def trial(engine, gg, body, cfg):
    import torch

    sites = cfg["layers"]
    donor = [b.p.split.load(gg, k, cfg["donors"][k], "cuda") for k in b.DONORS]
    files = {k: b.p.split.load(gg, k, info, "cuda") for k, info in cfg["files"].items()}
    ids = read(c.INPUTS)
    c.validate_ids(ids)
    size = cfg["batch_choice"]
    results = {k: [] for k in files}
    for j in range(0, len(ids), size):
        chunk = ids[j : j + size]
        seq = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(v, device="cuda") for v in chunk],
            batch_first=True,
            padding_value=engine.tok.pad_token_id,
        )
        batch = (
            seq,
            (
                torch.arange(len(seq), device=seq.device),
                seq.new_tensor([len(v) - 1 for v in chunk]),
            ),
        )
        base, states = b.capture(body, sites, batch)
        if j == 0 and not torch.equal(base, b.s.x.forward(body, batch)):
            raise ValueError("Capture changed the base output")
        for k, scores in measure([states[i] for i in sites], donor, files).items():
            results[k].extend(scores)
        print("Measured", j + len(chunk), flush=True)
    return results


def validate(data):
    n = len(c.panel()[0])
    if set(data) != set(b.r.BLEND):
        raise ValueError("Missing model")
    for rows in data.values():
        if len(rows) != n:
            raise ValueError("Incomplete task contrasts")
        for j, (score, error) in enumerate(rows):
            if not (
                math.isfinite(score)
                and math.isfinite(error)
                and error >= 0
                and error + 1e-8 >= (score - int(j % 2 == 0)) ** 2
            ):
                raise ValueError("Impossible normalized distance")


def checked():
    c.validate_ids(read(c.INPUTS))
    doc = read(DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Inputs or results changed")
    validate(doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "choice-response",
        DONE,
        ("./torch-run", "choice_response.py"),
        (c.INPUTS, b.DONE),
    )


def run():
    cfg = config()
    data = b.p.execute(cfg, trial)
    validate(data)
    if config() != cfg:
        raise ValueError("Changed adapters")
    write(DONE, {"config": cfg, "digest": digest(data), "data": data})
    checked()


if __name__ == "__main__":
    run()
