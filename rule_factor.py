"""Refit the instruction and clue factors independently under all name assignments."""

import itertools
import math
from collections import Counter

import rule_names as names
import rule_product as g
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, r, t, p = g.s, g.r, g.t, g.p
DONE = r.ROOT / "factor.json"
FILES = r.FACTORS
BOTH, GATE, CLUE, WRONG = FILES
COPIES = math.factorial(4)


def expand(pair):
    """Cycle the control labels in the original name order, fixed across permutations."""
    original = names.roles(pair[0][1])
    shift = dict(zip(original, original[1:] + original[:1], strict=True))
    result = []
    if len(pair) != 2 or any(
        names.roles(text) != original
        or names.solve(text) != answer
        or f"Exactly {count} of" not in text
        for (_, text, answer), count in zip(pair, ("one", "three"), strict=True)
    ):
        raise ValueError("Invalid instruction pair")
    for order in itertools.permutations(original):
        mapping = dict(zip(original, order, strict=True))
        for _, text, answer in pair:
            prompt = names.WORD.sub(
                lambda match, m=mapping: m.get(match[0], match[0]), text
            )
            winner = mapping[answer]
            if names.solve(prompt) != winner or names.roles(prompt) != list(order):
                raise ValueError("Changed logical roles")
            result.append((prompt, r.NAMES.index(winner), r.NAMES.index(shift[winner])))
    for side in (0, 1):
        for label in (1, 2):
            if Counter(x[label] for x in result[side::2]) != {
                r.NAMES.index(v): COPIES // 4 for v in original
            }:
                raise ValueError("Unbalanced labels")
    return result


def training(pairs):
    splits = r.validate_cases()
    train = {q.uid: q for q in splits["train"] if q.domain == "logic"}
    excluded = {
        frozenset(names.roles(q.prompt))
        for split, qs in splits.items()
        if split != "train"
        for q in qs
        if q.domain == "logic"
    }
    counts = Counter()
    rows = []
    for pair in pairs:
        if pair[0][0].split("-")[1] != "logic":
            continue
        group = []
        for uid, text, label in pair:
            q = train.get(uid)
            if q is None or text != q.prompt or q.answer.casefold() != label.casefold():
                raise ValueError("Unknown supervision")
            group.append((uid, text, q.answer))
        if group[0][0][:-1] != group[1][0][:-1]:
            raise ValueError("Mixed clue sets")
        key = frozenset(names.roles(group[0][1]))
        if key in excluded:
            raise ValueError("Overlapping name sets")
        counts[key] += 1
        rows.extend(expand(group))
    if (
        Counter(counts.values()) != {2: 17, 1: 2}
        or len({q for q, _, _ in rows}) != len(rows)
        or len(rows) != 1728
    ):
        raise ValueError("Wrong training coverage")
    return rows


def config():
    cfg, pairs = g.config()
    previous = read(g.DONE)
    if previous["config"] != cfg or digest(previous["data"]) != previous["digest"]:
        raise ValueError("Original product changed")
    g.validate(cfg, previous["data"])
    rows = training(pairs)
    return (
        {
            **cfg,
            "original": previous["digest"],
            "assignments": digest(rows),
            "copies": COPIES,
            "examples": len(rows),
            "augmentation": 1,
        },
        pairs,
        rows,
        previous["data"],
    )


def cross(old, new):
    import torch

    if new.shape != (2 * len(old) - 2, old.size(1)) or len(old) != len(r.NAMES) + 2:
        raise ValueError("Unexpected coefficient layout")
    return {
        BOTH: new[: len(old)],
        GATE: torch.cat((new[:2], old[2:])),
        CLUE: torch.cat((old[:2], new[2 : len(old)])),
        WRONG: torch.cat((new[:2], new[len(old) :])),
    }


def capture_prompts(engine, body, rows, *, replay=True):
    import torch

    tok = engine.tok
    prompts = [(r.live.DIRECT, q) for q, _, _ in rows]
    seqs = r.live.pr.tokenize(tok, prompts)["direct"]
    cached = r.cached("train", "direct")
    if len(seqs) != len(rows) or (
        replay
        and any(
            cached[prompts[i]] != seqs[i]
            for start in range(0, len(rows), 2 * COPIES)
            for i in (start, start + 1)
        )
    ):
        raise ValueError("Original prompt tokenization changed")
    features, scales = [], []
    for start in range(0, len(seqs), 72):
        batch = seqs[start : start + 72]
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(v, device="cuda") for v in batch],
            batch_first=True,
            padding_value=tok.pad_token_id,
        )
        pos = (
            torch.arange(len(ids), device=ids.device),
            ids.new_tensor([len(v) - 1 for v in batch]),
        )
        x, _, raw, _ = g.capture(body, (ids, pos))
        features.append(x)
        scales.append(g.rms(body, raw))
    return torch.cat(features), torch.cat(scales)


def protected(engine, body):
    import torch

    tok = engine.tok
    riddles = [q for q in r.panels()["train"] if q.domain == "riddle"]
    untouched = g.capture(body, g.payload(tok, riddles, "train"))[0]
    ids, pts = t.calibration(tok, "cuda")
    pos = torch.arange(len(ids), device=ids.device), pts[1][-len(ids) :]
    anchors = g.capture(body, (ids, pos))[0]
    if (len(untouched), len(anchors)) != (80, 136):
        raise ValueError("Wrong protected positions")
    return torch.cat((untouched, anchors))


def original_fit(rows, features, norm, anchors):
    import torch

    targets = torch.tensor([v[1:] for v in rows], device="cuda")
    request, signal = g.targets(targets[:, 0], norm, len(r.NAMES))
    _, displaced = g.targets(targets[:, 1], norm, len(r.NAMES))
    x = torch.cat((features / math.sqrt(COPIES), anchors))
    y = torch.cat((request, signal, displaced), dim=1) / math.sqrt(COPIES)
    y = torch.cat((y, y.new_zeros(len(anchors), y.size(1))))
    return r.cp.d.r.fit(x, x.new_zeros(y.size(1), x.size(1)), y)


def refit(engine, body, rows):
    return original_fit(
        rows, *capture_prompts(engine, body, rows), protected(engine, body)
    )


def experiment(engine, gg, body, cfg, pairs, rows, previous):
    import torch

    import bit_tensors

    old, columns, _, info = g.train(engine, body, pairs)
    if any(info[key] != previous["channels"][key] for key in ("ids", "block")):
        raise ValueError("Channel selection changed")
    factors = cross(old, refit(engine, body, rows))
    original = t.core.remember(engine)[p.LAYER]
    source = gg.GGUFReader(str(t.path(r.BASE)))
    layer = body.layers[p.LAYER]
    batches = {}
    for split in s.SPLITS:
        (ids, pos), labels = s.payload(engine.tok, split, "cuda")
        keep = pos[0] % 8 < 4
        batches[split] = (ids, (pos[0][keep], pos[1][keep])), labels[keep]

    def measure():
        return {
            key: g.margins(engine, s.x.forward(body, inputs), labels)
            for key, (inputs, labels) in batches.items()
        }

    def decode(key):
        book = gg.GGUFReader(str(t.path(key)))
        return tuple(bit_tensors.decode(v, "cuda") for v in p.values(book))

    base = measure()
    if any(base[k] != previous["measurements"][k]["base"] for k in batches):
        raise ValueError("Different baseline")
    reference = decode(g.ONE)
    files, measurements = {}, {}
    for k, coeff in factors.items():
        changes = g.edits(g.ONE, original, coeff, columns, info)
        sha = p.pack(gg, source, t.path(k), info["block"], info["ids"], changes, cfg)
        tensors = decode(k)
        if k == BOTH:
            combined = tensors
        gate = reference[0] if k == CLUE else combined[0]
        clue = reference[1] if k == GATE else combined[1]
        if (
            not torch.equal(tensors[0], gate)
            or not torch.equal(tensors[2], reference[2])
            or torch.equal(tensors[1], clue) != (k != WRONG)
        ):
            raise ValueError("Repacked control does not isolate the intended factor")
        with t.rollback(engine):
            t.core.assign(layer, tensors)
            measurements[k] = measure()
            t.core.assign(layer, decode(k))
            if measure() != measurements[k]:
                raise ValueError("Reload changed the margin")
        if measure() != base:
            raise ValueError("Rollback failed")
        files[k] = {"sha256": sha}
        print("Replayed", k, flush=True)
    return {"files": files, "measurements": measurements}


def validate(cfg, data):
    if (
        data["files"].keys() != FILES.keys()
        or data["measurements"].keys() != FILES.keys()
        or len({v["sha256"] for v in data["files"].values()}) != len(FILES)
    ):
        raise ValueError("Missing or identical factors")
    for k in FILES:
        panels = data["measurements"][k]
        if (
            len(data["files"][k]["sha256"]) != 64
            or t.path(k).stat().st_size != cfg["bytes"]
            or set(panels) != set(s.SPLITS)
            or any(
                len(v) != 4 * r.SIZES[key] or not all(map(math.isfinite, v))
                for key, v in panels.items()
            )
        ):
            raise ValueError("Invalid deployed factor or panel")


def verified():
    cfg, _, _, prior = config()
    doc = read(DONE)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed fitted factors")
    validate(cfg, doc["data"])
    return cfg, doc["data"], prior


def checked(k):
    cfg, data, _ = verified()
    return {**cfg, **data["files"][k]}


def job():
    from campaign import Work

    return Work(
        "rule-factor",
        DONE,
        ("./torch-run", "rule_factor.py"),
        (g.DONE, r.INPUTS, r.marker("teacher", "train")),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg, pairs, rows, prior = config()
    s.check_files(cfg)
    if checksum(t.path(g.ONE)) != prior["files"][g.ONE]["sha256"]:
        raise ValueError("Original gate file changed")
    with (
        torch.no_grad(),
        card_focus.deployed(t.b.SOURCE) as (engine, gg),
        s.recipient(engine, gg) as body,
    ):
        data = experiment(engine, gg, body, cfg, pairs, rows, prior)
    s.check_files(cfg)
    if config()[0] != cfg or any(
        checksum(t.path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Files changed")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    verified()


if __name__ == "__main__":
    run()
