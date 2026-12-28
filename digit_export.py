"""Export, reopen and test one physically wider FFN with a fitted input change."""

import digit_align as a
import ffn_residual as fmt
import layer_runtime
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

b, c, f, s = a.b, a.c, a.f, a.s
ROOT = f.ROOT / "hybrid"
DONE = ROOT / "complete.json"
ADAPTER = ROOT / "down.gguf"
FILES = {
    "block-match": "1.75B, fitted input",
    "block-wide": "1.75B, wider block",
    "block-shuffle": "1.75B, shuffled input",
    "block-repack": "1.75B, requantized block",
}
MODES = {
    "block-match": "matched",
    "block-wide": "unaltered",
    "block-shuffle": "shuffled",
    "block-repack": "unaltered",
}
SMALL = b.fold.WIDTH
WIDE = s.n.b.WIDTH
WIDTHS = [WIDE if i == a.I else SMALL for i in range(fmt.N)]
KEYS = fmt.o.names(a.I)


def model(k):
    if k not in FILES:
        raise ValueError("Unknown block change")
    return ROOT / (k + ".gguf")


def path(k):
    model(k)
    return ADAPTER


def budget(origin):
    extra = WIDE - SMALL
    groups = fmt.HIDDEN * (extra // 256)
    return {
        "parameters": origin["parameters"] + 3 * extra * fmt.HIDDEN,
        "adapter_parameters": s.d.RANK * (sum(WIDTHS) + fmt.N * fmt.HIDDEN),
        "before_header": origin["bytes"] + groups * (2 * 144 + fmt.BLOCK_BYTES),
    }


def config():
    # Pin the input fit to the checked repeat. The native runtime is verified
    # separately on the host since its server wrapper uses the host path.
    rec = read(a.REPEAT)
    data = rec["data"]
    if rec["digest"] != digest(data) or rec["config"]["tokens"] != c.REPEAT_PIN:
        raise ValueError("Invalid input fit")
    a.validate(data)
    parent = rec["config"]["reference"]
    return {
        "version": 1,
        "input": digest(rec),
        "source": parent,
        "layout": WIDTHS,
        "library": checksum(fmt.o.LIB),
        **budget(parent["origin"]),
    }


def packed(tensors):
    """Only two projection matrices incur a second round of quantization."""
    import torch

    if len(tensors) != 2 or any(
        t.shape != (WIDE, fmt.HIDDEN) or not torch.isfinite(t).all() for t in tensors
    ):
        raise ValueError("Unexpected projection")
    return {
        k: fmt.pack(t.detach().float().contiguous().cpu().numpy(), kind=12)
        for k, t in zip(KEYS[:2], tensors, strict=True)
    }


def write_model(g, base, donor, cfg, dest, updates):
    import numpy as np

    if updates and set(updates) != set(KEYS[:2]):
        raise ValueError("Expected gate and up together")
    header, offsets = fmt.resized_directory(
        base, SMALL, WIDTHS, ("Q3_K",), cfg["before_header"]
    )
    tmp = dest.with_suffix(".partial")

    def tensor(t):
        src = donor[t.name] if t.name in KEYS else t
        if src.tensor_type != t.tensor_type:
            raise ValueError("Different code type")
        return updates.get(t.name, src.data)

    with tmp.open("wb") as out:
        out.write(header)
        for t in base.tensors:
            fmt.write_at(out, offsets, t.name, tensor(t))
    new = g.GGUFReader(str(tmp))
    delta = len(header) - base.data_offset
    if (
        bytes(new.data[: new.data_offset]) != header
        or list(new.fields["mistral3.feed_forward_length"].contents()) != WIDTHS
        or sum(int(t.n_elements) for t in new.tensors) != cfg["parameters"]
        or tmp.stat().st_size != cfg["before_header"] + delta
        or not 0 < delta < 256
    ):
        raise ValueError("Incorrect physical size")
    for before, after in zip(base.tensors, new.tensors, strict=True):
        expected = tensor(before)
        if (
            before.name != after.name
            or before.tensor_type != after.tensor_type
            or not np.array_equal(after.data.reshape(-1), expected.reshape(-1))
        ):
            raise ValueError("Changed tensor " + before.name)
    sha = checksum(tmp)
    if dest.exists() and checksum(dest) != sha:
        raise ValueError("A previous export differs")
    tmp.replace(dest)
    return {"model": sha, "model_bytes": dest.stat().st_size, "header_growth": delta}


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    expected = a.checked(True)
    parent = cfg["source"]
    origin = parent["origin"]
    questions = a.panel(True)
    with torch.no_grad(), s.card_focus.deployed(s.n.SOURCE) as (engine, g):
        rows = f.material(engine.tok, questions)
        if digest(rows) != c.REPEAT_PIN:
            raise ValueError("Changed prompts")
        wide = c.retain(engine)[a.I]
        teacher = b.donor(g)
        with s.d.install(engine, teacher):
            y, _, _ = a.states(engine, rows[: f.SPLIT])
        donor_pair = teacher[a.I]
    del engine, teacher
    torch.cuda.empty_cache()
    native = b.fold.base
    core = native.core
    records = {}
    test = rows[f.SPLIT :]
    with torch.no_grad(), b.narrow(origin) as (engine, g):
        if f.material(engine.tok, questions) != rows:
            raise ValueError("Different tokenizer")
        old = b.load_adapter(g, a.r.n.path(a.r.PARENT), parent["parent"], SMALL)
        with s.d.install(engine, old):
            x, anchors, _ = a.states(engine, rows[: f.SPLIT])
            before = c.decisions(engine, test)
        if before != expected["small"]["unaltered"]:
            raise ValueError("Wrong starting model")
        fitted = {
            "matched": a.correction(x, y, anchors),
            "shuffled": a.correction(x, y[a.shuffled()], anchors),
        }
        active = list(old)
        active[a.I] = donor_pair
        reloaded = s.d.export(g, ADAPTER, active)
        adapter = {"sha256": checksum(ADAPTER), "bytes": ADAPTER.stat().st_size}
        base = g.GGUFReader(str(b.path(b.BASE)))
        donor = native.decode(g, s.n.b.path(s.n.SOURCE), origin["wide"])
        narrow = c.retain(engine)[a.I]
        layer = core.layers_of(engine)[a.I]
        try:
            for k, mode in MODES.items():
                update = {}
                if mode in fitted:
                    weights = a.fold(wide, fitted[mode])
                    update = packed(weights[:2])
                else:
                    weights = wide
                    if k == "block-repack":
                        update = packed(wide[:2])
                core.assign(layer, weights)
                with s.d.install(engine, active):
                    raw = c.decisions(engine, test)
                if raw != expected["wide"][mode]:
                    raise ValueError("Different fit before encoding")
                info = write_model(g, base, donor, cfg, model(k), update)
                book = native.decode(g, model(k), info["model"])
                restored = tuple(
                    native.tensors.decode(book[key], "cuda") for key in KEYS
                )
                core.assign(layer, restored)
                with s.d.install(engine, reloaded):
                    after = c.decisions(engine, test)
                if not update and raw != after:
                    raise ValueError("Unmodified donor lost accuracy on reload")
                records[k] = {**adapter, **info, "raw": raw, "encoded": after}
                print(k, raw["full"], after["full"], flush=True)
        finally:
            core.assign(layer, narrow)
        with s.d.install(engine, old):
            if before != c.decisions(engine, test):
                raise ValueError("Rollback failed")
    if cfg != config() or a.checked(True) != expected:
        raise ValueError("Changed input fit")
    data = {"edits": records}
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})


def validate(cfg, data, *, only=None):
    reference = read(a.REPEAT)["data"]
    exp = reference["wide"]
    edits = data["edits"]
    if set(edits) != set(FILES) or len({e["model"] for e in edits.values()}) != len(
        FILES
    ):
        raise ValueError("Missing or repeated weights")
    for k, item in edits.items():
        a.validate_score(item["encoded"])
        if (
            item["raw"] != exp[MODES[k]]
            or (k == "block-wide" and item["encoded"] != item["raw"])
            or item["model_bytes"] != cfg["before_header"] + item["header_growth"]
            or item["model_bytes"] != model(k).stat().st_size
            or not 0 < item["header_growth"] < 256
            or item["sha256"] != checksum(ADAPTER)
            or item["bytes"] != ADAPTER.stat().st_size
            or (only in (None, k) and item["model"] != checksum(model(k)))
        ):
            raise ValueError("Changed exported block")


def checked(only=None):
    if only is not None:
        model(only)
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed deployment")
    validate(doc["config"], doc["data"], only=only)
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "export-digit-block",
        DONE,
        ("./torch-run", "digit_export.py"),
        (a.REPEAT, layer_runtime.DONE),
    )


def report():
    from digit_report import totals
    from followups import row

    if not DONE.exists():
        return []
    edits = checked()["edits"]
    cfg = config()
    lines = [
        "## Does the layer 21 repair survive export?",
        "",
        "We [replace just one feed-forward block](ACTIVATIONS.md#can-one-physically-wider-layer-preserve-the-repair). The test uses the 400 questions from the input correction repeat, including the reference steps and preceding digits. Raw scores come before encoding. Reload scores come after decoding the exported weights in the same PyTorch evaluator. The independent native generation test uses another panel.",
        "",
        f"Each file has {cfg['parameters']:,} base parameters plus {cfg['adapter_parameters']:,} adapter parameters. Only the two input projections are requantized. The wider block control keeps the original packed weights. The requantized control repeats encoding without changing the input. The same mixed-width adapter is used throughout. Totals include that adapter once and exclude runtime libraries.",
        "",
        "| File | Base bytes | Adapter bytes | Total bytes | Raw /400 | Reload /400 | Raw pairs /200 | Reload pairs /200 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, name in FILES.items():
        rec = edits[k]
        x, y = rec["model_bytes"], rec["bytes"]
        before, left = totals(rec["raw"]["full"])
        after, right = totals(rec["encoded"]["full"])
        lines.append(
            row(name, f"{x:,}", f"{y:,}", f"{x + y:,}", before, after, left, right)
        )
    return [*lines, ""]


if __name__ == "__main__":
    run()
