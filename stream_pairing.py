"""Test whether a genuine counterfactual partner matters at constant rank and width."""

import argparse
import math

import stream_transfer as tr
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

p = tr.p
SEED = 546318
TOKENS = "43872e9874692e372c61d18a97d2794507835b63b0a3458acd929e046ba428f0"
SHIFTS = {"next": 1, "half": 4}
LABELS = {
    "intact": "Intact",
    "cut": "Cut",
    "both": "Full",
    "common": "True pairs",
    "next": "Shift one",
    "half": "Shift four",
}


def marker(role):
    return tr.marker(role).with_name("partner.json")


def path(role, key):
    if key not in SHIFTS:
        raise ValueError("Unknown control")
    return marker(role).with_name("partner-" + key + ".pt")


def config(role):
    source = tr.checked(role)
    if {q.prompt for q in tr.bal.fresh(SEED)} & {q.prompt for q in tr.bal.fresh()}:
        raise ValueError("Overlap with earlier probe")
    return {
        "source": digest(source),
        "version": 1,
        "tokens": TOKENS,
        "seed": SEED,
        "shifts": SHIFTS,
        "base": tr.config(role),
    }


def regroup(error, shift):
    """Roll only the second members, then put their averaged targets back in place."""
    import torch

    if error.ndim != 2 or len(error) != 256 or not 0 <= shift < 8:
        raise ValueError("Expected two positions and eight blocks of eight pairs")
    blocks = error.float().reshape(2, 8, 8, 2, -1)
    a, b = blocks.unbind(3)
    avg = (a + b.roll(-shift, 2)) * 0.5
    return torch.stack((avg, avg.roll(shift, 2)), 3).reshape_as(error)


def solver(layer, inputs, error, arm):
    return p.solve(inputs, regroup(error, SHIFTS[arm]), "both")


def cosine(first, second):
    def dot(u, v):
        return math.fsum(
            tr.geom.product(tuple(x.double() for x in a), tuple(x.double() for x in b))
            for a, b in zip(u, v, strict=True)
        )

    return dot(first, second) / math.sqrt(dot(first, first) * dot(second, second))


def analyze(sample, target, base):
    states, scores = sample
    common, change, margin, correct, both = tr.bal.prompt_scores(
        states, scores, target[0], base[0]
    )
    hits = scores[:, 1].reshape(-1, 2).bool().all(1).nonzero().flatten().tolist()
    return {
        "common": common,
        "change": change,
        "margin": margin,
        "correct": correct,
        "both": both,
        "hits": hits,
    }


def experiment(role, engine, cfg, fit, test):
    import torch

    def probe():
        return p.run_layers(engine, test)[:2]

    layers = tr.core.layers_of(engine)
    reference, indices = tr.calibrate(engine, fit, cfg)
    original = probe()
    result = {"scores": {}, "alignment": {}, "files": {}}
    device = fit[0].device
    with tr.sliced(layers, indices["cut"], cfg):
        base = probe()
        for key, sample in (("intact", original), ("cut", base)):
            result["scores"][key] = analyze(sample, original, base)
        full = torch.load(tr.path(role, "both"), weights_only=True, map_location="cpu")
        for key in ("both", "common", *SHIFTS):
            if key in SHIFTS:
                states, scores, factors = p.run_layers(
                    engine, fit, reference=reference, arm=key, solver=solver
                )
                dst = path(role, key)
                torch.save([(a.cpu(), b.cpu()) for a, b in factors], dst)
                result["files"][key] = {
                    "sha": checksum(dst),
                    "parameters": sum(a.numel() + b.numel() for a, b in factors),
                }
            else:
                dst = tr.path(role, key)
            loaded = torch.load(dst, weights_only=True, map_location="cpu")
            if key != "both":
                result["alignment"][key] = cosine(loaded, full)
            with p.d.install(engine, [(a.to(device), b.to(device)) for a, b in loaded]):
                if key in SHIFTS:
                    tr.same(
                        {"fit": (states, scores)},
                        {"fit": p.run_layers(engine, fit)[:2]},
                    )
                result["scores"][key] = analyze(probe(), original, base)
            tr.same({"test": base}, {"test": probe()})
            print(role, key, result["scores"][key]["both"], flush=True)
    tr.same({"test": original}, {"test": probe()})
    return result


def validate(role, cfg, data):
    if set(data["scores"]) != set(LABELS) or set(data["files"]) != set(SHIFTS):
        raise ValueError("Missing conditions")
    n = cfg["layers"] * cfg["rank"] * (cfg["hidden"] + cfg["keep"])
    for k, meta in data["files"].items():
        if meta != {"sha": checksum(path(role, k)), "parameters": n}:
            raise ValueError("Changed control")
    if len({m["sha"] for m in data["files"].values()}) != 2:
        raise ValueError("Duplicate control")
    c = data["alignment"]
    if set(c) != {"common", *SHIFTS} or not all(abs(x) <= 1 + 1e-9 for x in c.values()):
        raise ValueError("Bad alignment")
    for key, s in data["scores"].items():
        hits = s["hits"]
        errors = s["common"], s["change"]
        if (
            not all(math.isfinite(v) for v in (*errors, s["margin"]))
            or min(errors) < 0
            or hits != sorted(set(hits))
            or not set(hits) <= set(range(64))
            or len(hits) != s["both"]
            or not 2 * len(hits) <= s["correct"] <= 64 + len(hits)
            or (key == "intact" and errors != (0, 0))
            or (key == "cut" and errors != (1, 1))
        ):
            raise ValueError("Invalid probe")


def checked(role):
    doc = read(marker(role))
    cfg = config(role)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Pairing control changed")
    validate(role, cfg["base"], doc["data"])
    return doc["data"]


def run(role):
    import torch

    torch.set_num_threads(2)
    cfg = config(role)
    engine = tr.Student(role=role, direct=True)
    with torch.no_grad():
        fit = tr.batches(engine)["fit"]
        test = tr.bal.direct(engine.tok, "cuda", seed=SEED)
        ids, pts, labels = test
        if digest([x.tolist() for x in (ids, *pts, labels)]) != TOKENS:
            raise ValueError("Different token sequences")
        data = experiment(role, engine, cfg["base"], fit, test)
    validate(role, cfg["base"], data)
    if config(role) != cfg:
        raise ValueError("Changed source")
    write(marker(role), {"config": cfg, "data": data, "digest": digest(data)})
    checked(role)


def report():
    rows = []
    for role, name in tr.LABELS.items():
        if not marker(role).exists():
            continue
        result = checked(role)
        scores = result["scores"]
        original = set(scores["intact"]["hits"])
        real = set(scores["common"]["hits"])
        for k, label in LABELS.items():
            item = scores[k]
            c = result["alignment"].get(k)
            hits = set(item["hits"])
            rows.append(
                row(
                    name,
                    label,
                    "–" if c is None else f"{c:.4f}",
                    f"{100 * item['change']:.2f}%",
                    f"{item['margin']:.3f}",
                    item["correct"],
                    len(hits),
                    len(hits & original),
                    f"{len(real - hits)} / {len(hits - real)}",
                )
            )
    if not rows:
        return [
            "### Does a repair need the correct counterfactual partner?",
            "",
            "The [partner controls](ACTIVATIONS.md#does-a-repair-need-the-correct-counterfactual-partner) are pending. Both use the same training questions with different pairings.",
            "",
        ]
    return [
        "### Does a repair need the correct counterfactual partner?",
        "",
        "We [shifted the second member](ACTIVATIONS.md#does-a-repair-need-the-correct-counterfactual-partner) by one or four places among eight similar exercises. The true and shifted fits see the same inputs. Cosine compares each weight update with the full correction. Change error compares the response to a new premise with that of the intact file, as a percentage of the uncorrected cut's error.",
        "",
        "At the first differing answer token we supply the shared prefix. Margin measures the correct token's log odds against the other answer. A hit requires the highest score across the vocabulary. Each complete pair needs two hits. Kept counts pairs also solved by the intact model. The last column compares the true pairing with each row on the same 64 fresh pairs. This tests a token decision within one model family.",
        "",
        "| Model | Fit | Cosine | Change error | Margin | Hits /128 | Pairs /64 | Kept | True only / row only |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    for role in tr.SIZES:
        yield Work(
            "stream-pairing-" + role,
            marker(role),
            ("./torch-run", "stream_pairing.py", role),
            (tr.marker(role),),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=tr.SIZES)
    run(parser.parse_args().role)
