"""Test the measured channel edits in fully encoded, stand-alone files."""

import hashlib

import channel_rank as rank
import channel_replay as replay
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, base, b = rank.s, rank.base, rank.b
ROOT = s.ROOT / "ranked"
ARMS = {
    "rank-reply": ("reply", True),
    "rank-power-blocks": ("slim-power", True),
    "rank-energy": ("energy", True),
    "rank-reply-only": ("reply", False),
    "rank-energy-only": ("energy", False),
    "rank-reply-blocks": ("slim-response", True),
    "rank-draw": ("draw", True),
}
FILES = {
    k: rank.ARMS[key] + (", output refit" if refit else ", cut only")
    for k, (key, refit) in ARMS.items()
}
EVIDENCE = {k: FILES[k] for k, (key, refit) in ARMS.items() if refit and key != "draw"}
DONE = ROOT / "complete.json"


def path(k):
    if k not in ARMS:
        raise ValueError("Missing deployment arm")
    return b.o.t.FOLDER / (k + ".gguf")


def spec():
    cfg = s.spec()
    return {
        **cfg,
        "ranked": read(rank.DONE)["digest"],
        "replayed": read(replay.DONE)["digest"],
        "library": checksum(b.f.o.LIB),
        "arms": digest(ARMS),
    }


def project(original, saved, keep, refit):
    import torch

    result = []
    for (x, y, z), ids, corrected in zip(original, keep, saved, strict=True):
        down = corrected if refit else z.index_select(1, ids)
        if not torch.isfinite(down).all():
            raise ValueError("Nonfinite weights")
        result.append((x.index_select(0, ids), y.index_select(0, ids), down))
    return result


def code(t, layer, index, ids, edited, *, original=None):
    import numpy as np

    if original is None:
        original = b.WIDTH
    if index < 2:
        return np.ascontiguousarray(t.data.reshape(original, -1)[ids[layer]])
    array = edited[layer][2].float().contiguous().cpu().numpy()
    if array.shape != (b.f.HIDDEN, ids.shape[1]):
        raise ValueError("Unexpected output projection")
    return b.f.pack(array)


def export(g, parent, cfg, k, keep, edited):
    return write_compact(g, parent, cfg, path(k), keep, edited, b.WIDTH, s.WIDTH)


def write_compact(g, parent, cfg, dest, keep, edited, original, target):
    import torch

    if keep.shape != (b.f.N, target) or not 0 < target < original:
        raise ValueError("Inconsistent target width")
    tmp = dest.with_suffix(".partial")
    header, offsets = b.f.resized_directory(
        parent, original, target, ("Q3_K",), cfg["bytes"]
    )
    targets = {
        name: (i, j) for i in range(b.f.N) for j, name in enumerate(b.f.o.names(i))
    }
    hashes = {}
    ids = keep.cpu().numpy()
    with tmp.open("wb") as out:
        out.write(header)
        for t in parent.tensors:
            key = t.name
            x = (
                code(t, *targets[key], ids, edited, original=original)
                if key in targets
                else t.data
            )
            b.f.write_at(out, offsets, key, x)
            hashes[key] = hashlib.sha256(x).digest()
    fresh = g.GGUFReader(str(tmp))
    if (
        tmp.stat().st_size != cfg["bytes"]
        or bytes(fresh.data[: fresh.data_offset]) != header
        or sum(int(t.n_elements) for t in fresh.tensors) != cfg["parameters"]
    ):
        raise ValueError("Wrong deployment size")
    decoded = [[None] * 3 for _ in edited]
    for t, u in zip(parent.tensors, fresh.tensors, strict=True):
        if (
            t.name != u.name
            or t.tensor_type != u.tensor_type
            or hashes[t.name] != hashlib.sha256(u.data).digest()
        ):
            raise ValueError("Failed byte comparison")
        if t.name in targets:
            layer, axis = targets[t.name]
            v = base.tensors.decode(u, keep.device)
            if v.shape != edited[layer][axis].shape or (
                axis < 2 and not torch.equal(v, edited[layer][axis])
            ):
                raise ValueError("Changed channel order")
            decoded[layer][axis] = v
    sha = checksum(tmp)
    tmp.replace(dest)
    return sha, decoded


def build():
    import torch

    replication = replay.checked()
    expected = {k: v["trial"] for k, v in replication.items()}
    cfg = spec()
    with s.focus.deployed() as (engine, g):
        parent = g.GGUFReader(str(s.n.path(s.SOURCE)))
        panels = base.batches(engine.tok)
        with torch.no_grad():
            raw = base.logits(engine, panels)
            if base.measurements(raw, panels) != read(s.DONE)["data"]["base"]:
                raise ValueError("Changed parent")
            original = base.core.remember(engine)
            files = {}
            for k, (key, refit) in ARMS.items():
                ids, saved = replay.frozen(key, replication[key], "cuda")
                if digest(ids.cpu().tolist()) != expected[key]["order"]:
                    raise ValueError("Different sorting plan")
                keep = ids[:, : s.WIDTH]
                before = (
                    expected[key]["corrected"]["scores"]
                    if refit
                    else expected[key]["simple"]["physical"]
                )
                marker = path(k).with_suffix(".json")
                if marker.exists():
                    meta = read(marker)
                    if (
                        any(meta[t] != v for t, v in cfg.items())
                        or meta["format"] != k
                        or meta["before"] != before
                        or checksum(path(k)) != meta["sha256"]
                    ):
                        raise ValueError("Stale resume")
                else:
                    edited = project(original, saved, keep, refit)
                    trial = rank.run_at(engine, panels, original, raw, edited)
                    if trial["scores"] != before:
                        raise ValueError("Unreplicated edit")
                    sha, decoded = export(g, parent, cfg, k, keep, edited)
                    verified = rank.run_at(engine, panels, original, raw, decoded)
                    meta = {
                        **cfg,
                        "sha256": sha,
                        "format": k,
                        "before": before,
                        "after": verified["scores"],
                    }
                    del edited, decoded
                    write(marker, meta)
                files[k] = digest(meta)
                print(
                    "Verified",
                    k,
                    [
                        sum(v[t] for v in meta["after"].values())
                        for t in ("joint", "exact", "sets")
                    ],
                    flush=True,
                )
    write(DONE, {"spec": cfg, "files": files})


def checked(k):
    index = read(DONE)
    cfg = spec()
    meta = read(path(k).with_suffix(".json"))
    if (
        index["spec"] != cfg
        or set(index["files"]) != set(ARMS)
        or index["files"][k] != digest(meta)
        or meta["format"] != k
        or any(meta[t] != v for t, v in cfg.items())
        or path(k).stat().st_size != cfg["bytes"]
    ):
        raise ValueError("Different ranked export")
    return meta


def jobs():
    from campaign import Work

    yield Work(
        "channel-rank-deploy",
        DONE,
        ("./torch-run", "channel_deploy.py"),
        (replay.DONE,),
    )
    for k in FILES:
        yield from s.trials(k, DONE, s.SOURCE)


def report():
    from followups import row

    if not DONE.exists():
        return []
    lines = []
    for k, label in FILES.items():
        meta = checked(k)
        lines.append(
            row(
                label,
                *(
                    sum(r[x] for r in meta[stage].values())
                    for stage in ("before", "after")
                    for x in ("joint", "exact", "sets")
                ),
            )
        )
    return [
        "### Does the channel edit survive encoding?",
        "",
        "Each new file has 2,079,489,024 parameters in 1,254,497,184 bytes. Copy gate and input rows in order, encode the changed output columns in Q3_K and preserve the rest byte for byte. Compare the same first tokens in memory and after reloading. Lookup counts pairs out of 24, Rules counts tokens out of 72 and Sets counts complete groups of six out of twelve. See the separate full-answer tests before judging retention.",
        "",
        "| Order | Lookup before | Rules | Sets | Lookup after | Rules | Sets |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    if not DONE.exists():
        build()
    for k in FILES:
        checked(k)
