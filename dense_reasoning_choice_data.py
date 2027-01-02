"""Align training-only teacher changes with actual native prompts and logits."""

from collections import Counter, defaultdict
from pathlib import Path

import dense_reasoning_choice_trace as c

SCRIPT = Path(__file__)
t, p, b, r, e = c.t, c.p, c.b, c.r, c.e


def disjoint():
    train = set(r.p.all_requests(r.reference(r.TUNE)[0]))
    held = [
        {v for mode in b.FORMS for v in e.test.cohort(panel).requests(mode)}
        for panel in e.test.PANELS
    ]
    if not train or len(set.union(train, *held)) != len(train) + sum(map(len, held)):
        raise ValueError("Overlap between training and tests")


def curriculum(tok):
    """Identify each predicted step, its legal vocabulary and the decision pair."""
    import numpy as np

    disjoint()
    items = [
        (p.fit.tokens.encode(tok, item), item[1]) for item in p.fit.tokens.examples()
    ]
    raw = t.ids_checked()
    labels, group, lookup = [], [], {}
    possible = defaultdict(set)
    for ((skill, turn), whole, answer), key in sorted(
        items, key=lambda v: len(v[0][1])
    ):
        start = len(labels)
        if (
            key in lookup
            or t.row_inputs(whole, answer) != raw[start : start + len(answer)]
        ):
            raise ValueError("Misaligned training prefix")
        lookup[key] = start
        for j, target in enumerate(answer):
            g = (skill, turn, j, target == c.EOS)
            labels.append(target)
            group.append(g)
            possible[g].add(target)
    if labels != c.targets(raw) or tok.eos_token_id != c.EOS:
        raise ValueError("Different target token")
    mapping = {v: i for i, v in enumerate(c.config()["vocab"])}
    y = np.asarray([mapping[v] for v in labels])
    legal = np.asarray([[v in possible[g] for v in mapping] for g in group])
    pairs = []
    for skill, pair in r.pairs(r.TUNE):
        a, z = [lookup[k] for k, _ in pair]
        if (
            group[a] != group[z]
            or group[a][0] != skill
            or labels[a] == labels[z]
            or any(tok.decode([labels[lookup[k]]]).strip() != s for k, s in pair)
        ):
            raise ValueError("Wrong decision in pair")
        pairs.append((a, z))
    pairs = np.asarray(pairs)
    if (
        pairs.shape != (144, 2)
        or len(set(pairs.flatten())) != 288
        or Counter(legal.sum(1)) != {1: 408, 2: 240, 3: 96}
        or not (legal[pairs.ravel()].sum(1) >= 2).all()
    ):
        raise ValueError("Unexpected decision inventory")
    return y, legal, pairs


def readout():
    """Decode tied GGUF action rows. Keep native logits as the baseline."""
    import gguf
    import numpy as np

    c.checked()
    rr = gguf.GGUFReader(str(p.s.model(p.MAIN)))
    table = {a.name: a for a in rr.tensors}
    embedding = table["token_embd.weight"]
    if (
        "output.weight" in table
        or embedding.tensor_type != gguf.GGMLQuantizationType.Q6_K
    ):
        raise ValueError("Different token table")
    ids = np.array(c.config()["vocab"])
    head = gguf.quants.dequantize(
        embedding.data.reshape(131072, -1)[ids], embedding.tensor_type
    )
    basis = head.astype(np.float64) * table["output_norm.weight"].data.reshape(p.W)
    eps = rr.fields["mistral3.attention.layer_norm_rms_epsilon"].contents()
    raw = np.fromfile(c.DATA, dtype="<f4").reshape(t.STEPS, c.width())
    x, h, logits, best = np.split(
        raw, [r.WIDTH, r.WIDTH + p.W, r.WIDTH + p.W + len(ids)], axis=1
    )
    rms = np.sqrt(np.mean(h.astype(np.float64) ** 2, axis=1) + eps)
    top = best.reshape(len(x), c.TOP, 2)
    rivals = top[:, :, 0].astype(np.int64)
    score = top[:, :, 1]
    if (
        not np.isfinite(raw).all()
        or not (top[:, :, 0] == rivals).all()
        or rivals.min() < 0
        or rivals.max() >= 131072
        or (np.diff(score, axis=1) > 0).any()
        or (np.diff(np.sort(rivals, axis=1), axis=1) == 0).any()
        or (score[:, 0] < logits.max(1)).any()
    ):
        raise ValueError("Inconsistent top tokens")
    for i, k in enumerate(ids):
        row, col = np.where(rivals == k)
        if not np.array_equal(logits[row, i], score[row, col]):
            raise ValueError("Wrong score")
    # A single token native matmul may round the normalized state.
    diff = (h @ basis.T) / rms[:, None] - logits
    error = float(np.linalg.norm(diff) / np.linalg.norm(logits))
    if not 0 <= error < 0.05:
        raise ValueError(f"Different tied readout {error}")
    return x, rms, basis, logits, rivals, score, error
