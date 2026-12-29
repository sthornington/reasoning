"""Factor out the change in adapter norm when protecting native activations."""

import math

import rule_rank_sort as rank
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

anchor, m, fit = rank.anchor, rank.m, rank.fit
ROOT = anchor.ROOT / "strength"
DONE = ROOT / "scaled.json"
ARMS = ("scaled", "restored-strength")
TARGETS = {"scaled": ("plain", "after"), "restored-strength": ("after", "plain")}


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown gain")
    return ROOT / (arm + ".gguf")


def job():
    from campaign import Work

    return Work(
        "rule-anchor-gain", DONE, ("./torch-run", "rule_anchor_gain.py"), (anchor.DONE,)
    )


def config():
    records = anchor.checked()
    return {
        "version": 1,
        "source": digest(records),
        "model": anchor.config()["model"],
        "rank": 4,
        "sites": anchor.SITES,
        "parameters": fit.PARAMETERS,
    }


def size(pair):
    matrices = tuple(t.detach().cpu().double() for t in pair)
    return math.sqrt(rank.inner(matrices, matrices))


def compare_strength():
    """Measure weight changes in the exported adapters with the common scale canceled."""
    anchor.checked()
    gg = m.base.tensors.library()
    sizes = {
        arm: [size(pair) for pair in rank.original(gg, "cpu", arm)]
        for arm in anchor.ARMS
    }
    for a, b in (("during", "shuffled"), ("after", "plain"), ("during", "plain")):
        x, y = sizes[a], sizes[b]
        ratios = [u / v for u, v in zip(x, y, strict=True)]
        print(
            a,
            b,
            "combined",
            math.hypot(*x) / math.hypot(*y),
            "layer range",
            min(ratios),
            max(ratios),
        )


def match(source, target):
    import torch

    a, b = source
    if source[0].shape != target[0].shape or not torch.equal(b, target[1]):
        raise ValueError("The projection must preserve output factors")
    n, goal = map(size, (source, target))
    if not 0 < min(n, goal) or not math.isfinite(n + goal):
        raise ValueError("Degenerate update")
    scaled = ((a.float() * (goal / n)).half(), b)
    got = size(scaled)
    if not abs(got / goal - 1) < 0.001:
        raise ValueError("Mismatched weight strength")
    return scaled, [n, goal, got]


def validate(data, parents):
    if set(data) != set(ARMS) or len(
        {v["sha256"] for v in (*parents.values(), *data.values())}
    ) != len(parents) + len(data):
        raise ValueError("Invalid strength comparison")
    for method, item in data.items():
        if (
            len(item["sizes"]) != len(anchor.SITES)
            or item["bytes"] != parents["plain"]["bytes"]
        ):
            raise ValueError("Changed size")
        for (a, b, c), (x, y, _) in zip(
            item["sizes"], data["scaled"]["sizes"], strict=True
        ):
            if not (
                0 < y <= x < math.inf
                and abs(c / b - 1) < 0.001
                and (a, b) == ((x, y) if method == "scaled" else (y, x))
            ):
                raise ValueError("Unmatched layer")
        if len(item["predictions"]) != 8:
            raise ValueError("Missing probe")
        for (n, k, s, t), (count, _, base, _) in zip(
            item["predictions"], parents["plain"]["predictions"], strict=True
        ):
            if n != count or s != base or not (0 <= k <= n and 0 <= t < math.inf):
                raise ValueError("Different calibration or invalid probe")


def checked():
    doc = read(DONE)
    data = doc["files"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed strength study")
    validate(data, anchor.checked())
    for arm, record in data.items():
        if (
            checksum(path(arm)) != record["sha256"]
            or path(arm).stat().st_size != record["bytes"]
        ):
            raise ValueError("Changed adapter")
    return data


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    sources = anchor.checked()
    _, groups = anchor.material(True)
    base, _ = m.layer_trial.file_info(anchor.MODEL)
    gg = m.base.tensors.library()
    engine, _ = m.load_deployed(gg, m.base.decode(gg, base, cfg["model"]))
    fingerprint = m.base.fingerprint(engine.model)
    batches = [
        m.nt.transfer.batch(group, engine.tok.pad_token_id, "cuda") for group in groups
    ]
    before = anchor.observe(engine, batches)
    weights = {}
    for key in ("plain", "after"):
        weights[key] = rank.original(gg, "cuda", key)
        with fit.attach(engine, anchor.SITES, weights[key]):
            if (
                anchor.comparison(before, anchor.observe(engine, batches))
                != sources[key]["predictions"]
            ):
                raise ValueError("Original edit did not replay")
    files = {}
    for arm, (source, target) in TARGETS.items():
        pairs = [
            match(a, b) for a, b in zip(weights[source], weights[target], strict=True)
        ]
        factors, norms = zip(*pairs, strict=True)
        with fit.attach(engine, anchor.SITES, factors):
            current = anchor.observe(engine, batches)
        loaded = fit.down_lora.export(
            gg, path(arm), factors, layers=anchor.SITES, alpha=8
        )
        with fit.attach(engine, anchor.SITES, loaded):
            if current != anchor.observe(engine, batches) or current == before:
                raise ValueError("Incorrect adapter reload")
        if before != anchor.observe(engine, batches):
            raise ValueError("Model did not reset")
        files[arm] = {
            "sizes": list(norms),
            "predictions": anchor.comparison(before, current),
            "bytes": path(arm).stat().st_size,
            "sha256": checksum(path(arm)),
        }
        print("Reloaded", arm, [v[1] for v in files[arm]["predictions"]], flush=True)
    validate(files, sources)
    if (
        cfg != config()
        or checksum(base) != cfg["model"]
        or fingerprint != m.base.fingerprint(engine.model)
    ):
        raise ValueError("Changed study")
    write(DONE, {"config": cfg, "files": files, "digest": digest(files)})
    checked()


if __name__ == "__main__":
    run()
