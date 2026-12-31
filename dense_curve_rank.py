"""Sort native FFN channels by contributions to a measured second difference."""

import math
import random
import sys
from pathlib import Path

import dense_branch_audit as audit
from binding_portable import checksum
from width_study import read

p = audit.parts
m = p.direct.m
COUNT = 32
RULES = ("greedy", "size", "random")
SEED = 231205
ORIG, NEW = audit.PANELS


def marker(panel):
    return p.folder(panel) / "order.json"


def cfg(panel):
    return {
        "code": checksum(Path(__file__)),
        "panel": panel,
        "audit": read(audit.marker(panel))["digest"],
        "history": audit.config(panel),
        "earlier": read(marker(ORIG))["digest"] if panel == NEW else None,
    }


def rank(terms, target, count):
    import numpy as np

    if (
        terms.ndim != 2
        or target.shape != (terms.shape[0],)
        or not 0 < count <= terms.shape[1]
        or not np.isfinite(terms).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Wrong selection inputs")
    energy = np.einsum("ij,ij->j", terms, terms)
    indices = []
    residual = target.copy()
    for _ in range(count):
        benefit = 2 * (residual @ terms) - energy
        benefit[indices] = -np.inf
        j = int(benefit.argmax())
        indices.append(j)
        residual -= terms[:, j]
    return {
        "greedy": indices,
        "size": np.argsort(-energy, kind="stable")[:count].tolist(),
        "random": random.Random(SEED).sample(range(len(energy)), count),
    }


def reconstruct(terms, target, choices):

    denominator = float(target @ target)

    def unexplained(v):
        error = target - v
        return float(error @ error) / denominator

    if denominator <= 0:
        raise ValueError("No measured curvature")
    out = {k: unexplained(terms[:, ids].sum(axis=1)) for k, ids in choices.items()}
    out["all"] = unexplained(terms.sum(axis=1))
    return out


def design(states, ids, readout, projection):
    import numpy as np

    def second(k):
        original, zero, double = (
            states[v][k][ids].astype("d") for v in ("original", "zero", "double")
        )
        return (zero - original) + (double - original)

    response = (second("base") + second("adapter")) @ readout.T
    curves = second("feature")
    values = np.einsum("nc,dc->ndc", curves, projection)
    return values.reshape(response.size, -1), response.ravel()


def checked(panel, path=None):
    doc = p.c.load(path or marker(panel), cfg(panel))
    choices = doc["choices"]
    if set(choices) != set(RULES) or any(
        len(v) != COUNT
        or len(set(v)) != COUNT
        or any(type(i) != int or not 0 <= i < p.FEATURE for i in v)
        for v in choices.values()
    ):
        raise ValueError("Invalid selections")
    if panel == NEW and checked(ORIG)["choices"] != choices:
        raise ValueError("Refitting on replication inputs")
    if len(doc["scores"]) != 2 or any(
        set(v) != {*RULES, "all"}
        or not all(math.isfinite(q) and q >= 0 for q in v.values())
        for v in doc["scores"]
    ):
        raise ValueError("Invalid estimates")
    return doc


def projection(gg, model, adapter):
    import numpy as np

    w = {t.name: t for t in gg.GGUFReader(str(model)).tensors}
    e = w["token_embd.weight"]
    digit = gg.dequantize(
        e.data.reshape(131072, -1)[list(p.earlier.trial.data.DIGITS)], e.tensor_type
    ).astype("d")
    digit *= w["output_norm.weight"].data.ravel()
    digit -= digit.mean(axis=0)
    t = w["blk.25.ffn_down.weight"]
    a, b, scale = audit.weights(gg, adapter)
    base = gg.dequantize(t.data.reshape(p.HIDDEN, -1), t.tensor_type)
    projected = digit @ base + (digit @ b) @ a * scale
    if projected.shape != (10, p.FEATURE) or not np.allclose(
        projected.sum(axis=0), 0, atol=1e-9
    ):
        raise ValueError("Readout changed")
    return digit, projected


def run(panel):
    import numpy as np

    import bit_tensors

    if marker(panel).exists():
        return checked(panel)
    audit.checked(panel)
    config = cfg(panel)
    inputs = p.direct.source(panel).data.checked()
    states = np.memmap(p.trace(panel), mode="r", dtype=audit.layout(), shape=(p.N,))
    _, files, _ = p.setup(panel)
    digit, weights = projection(bit_tensors.library(), *files)
    scores = []
    choices = checked(ORIG)["choices"] if panel == NEW else None
    for part in (0, 1):
        ids = m.group(inputs, part, "same")
        if len(ids) != 128 or (part == 0 and max(ids) >= p.N // 2):
            raise ValueError("Invalid split")
        terms, target = design(states, ids, digit, weights)
        if choices is None:
            choices = rank(terms, target, COUNT)
        scores.append(reconstruct(terms, target, choices))
    p.c.save(
        marker(panel),
        config,
        {"choices": choices, "scores": scores},
        lambda path: checked(panel, path),
    )
    print("Verified channel reconstruction", panel, scores, flush=True)


def job(panel):
    from campaign import Work

    needs = (audit.marker(panel),)
    if panel == NEW:
        needs = (*needs, marker(ORIG))
    return Work(
        "curve-rank-" + panel,
        marker(panel),
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--curve-rank", panel),
        needs,
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
