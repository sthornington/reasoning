"""Move only the route-training delta onto the original, full-width text backbone."""

import argparse
import hashlib
import shutil
from contextlib import ExitStack

from binding_portable import native_identity
from depth_fit import FINAL, label, marker
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from relay_study import ROOT, collect, protocol
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import SEEDS, read

SEED = SEEDS[0]
ARMS = {
    "plain": "Original text",
    "transfer": "Trained change",
    "rotate": "Rotated change",
}
BASE, FIT = label(SEED, "base"), label(SEED, "weakpermuted")
SITES = tuple(
    f"model.layers.{i}.self_attn.{k}_proj.weight" for i in range(4, 10) for k in "qv"
)


def name(arm):
    if arm not in ARMS:
        raise ValueError("Unexpected transplant")
    return "fullwidth_" + arm


def candidates(seed):
    return {name(k): "3.43B · " + v for k, v in ARMS.items()} if seed == SEED else {}


def spec():
    from reasoning_guard import ORIGINALS

    before, after = [read(marker(SEED, k)) for k in ("base", "weakpermuted")]
    if before["model"] != after["spec"]["source"] or (
        after["spec"]["start"],
        after["spec"]["span"],
    ) != (4, 6):
        raise ValueError("Unmatched route training")
    count, fp = ORIGINALS["student"]
    return {
        "original": fp,
        "parameters": count,
        "before": before["model"],
        "after": after["model"],
        "sites": list(SITES),
        "route": protocol(FINAL),
        "rotation": 128,
    }


def moved(weight, change, arm, width=128):
    if (
        arm not in ("rotate", "transfer")
        or weight.shape != change.shape
        or weight.shape[0] <= width
        or weight.shape[0] % width
    ):
        raise ValueError("Invalid head layout")
    if arm == "rotate":
        change = change.roll(width, dims=0)
    return (weight.float() + change).to(weight.dtype)


def changes(info, stack):
    import torch
    from safetensors import safe_open

    reps = []
    for n, fp in ((BASE, info["before"]), (FIT, info["after"])):
        f = LAB / n / "model/model.safetensors"
        if native_identity(f) != fp:
            raise ValueError("Unverified route input")
        reps.append(stack.enter_context(safe_open(f, framework="pt", device="cpu")))
    a, b = reps
    if set(a.keys()) != set(b.keys()) or not set(SITES) <= set(a.keys()):
        raise ValueError("Incompatible tensors")
    delta = {}
    for k in sorted(a.keys()):
        old, new = a.get_tensor(k), b.get_tensor(k)
        if not torch.equal(old.view(torch.int16), new.view(torch.int16)):
            if k not in SITES:
                raise ValueError("Off-site changes in learned edit")
            delta[k] = new.float() - old.float()
    if set(delta) != set(SITES):
        raise ValueError("Missing route update")
    return delta


def original(info, stack):
    import torch
    from safetensors import safe_open

    state = {}
    for file in sorted(path_for("student").glob("model-*.safetensors")):
        obj = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
        for key in sorted(obj.keys()):
            if key.startswith("language_model.model."):
                k = key.removeprefix("language_model.")
                if k in state:
                    raise ValueError("Duplicate parameter")
                state[k] = obj.get_tensor(key)
    h = hashlib.sha256()
    for key, w in sorted(state.items()):
        if w.dtype != torch.bfloat16:
            raise ValueError("Unexpected precision")
        h.update(key.removeprefix("model.").encode())
        h.update(w.view(torch.uint8).numpy())
    if (
        h.hexdigest() != info["original"]
        or sum(w.numel() for w in state.values()) != info["parameters"]
    ):
        raise ValueError("Wrong text parent")
    return state


def build():
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    info = spec()
    text = read(path_for("student") / "config.json")["text_config"]
    config = read(LAB / BASE / "model/config.json")
    config["intermediate_size"] = text["intermediate_size"]
    if (
        not text["tie_word_embeddings"]
        or any(config[k] != v for k, v in text.items())
        or config["head_dim"] != 128
    ):
        raise ValueError("Model configuration mismatch")
    with ExitStack() as stack:
        delta = changes(info, stack)
        parent = original(info, stack)
        for arm in ARMS:
            dest = LAB / name(arm)
            tmp = dest.with_suffix(".partial")
            model = (dest if dest.exists() else tmp) / "model"
            weights = dict(parent)
            norms = {}
            if arm != "plain":
                for k, d in delta.items():
                    weights[k] = moved(parent[k], d, arm)
                    norms[k] = (weights[k].float() - parent[k].float()).norm().item()
                    if not 0 < norms[k] < float("inf"):
                        raise ValueError("Null or nonfinite correction")
            f = model / "model.safetensors"
            if not dest.exists():
                model.mkdir(parents=True, exist_ok=True)
                for fname in (
                    "chat_template.jinja",
                    "tokenizer_config.json",
                    "tokenizer.json",
                    "generation_config.json",
                ):
                    shutil.copyfile(LAB / BASE / "model" / fname, model / fname)
                write(model / "config.json", config)
                save_file(weights, f, metadata={"format": "pt"})
            with safe_open(f, framework="pt", device="cpu") as out:
                if (
                    set(out.keys()) != set(weights)
                    or read(model / "config.json") != config
                ):
                    raise ValueError("Incomplete reference")
                for k, w in weights.items():
                    if not torch.equal(
                        out.get_tensor(k).view(torch.int16), w.view(torch.int16)
                    ):
                        raise ValueError("Incorrect export")
            record = {
                "parameters": info["parameters"],
                "bytes": f.stat().st_size,
                "digest": native_identity(f),
            }
            meta = {"spec": info, "arm": arm, "norms": norms, "model": record["digest"]}
            if not dest.exists():
                write(tmp / "export.json", record)
                write(tmp / "transfer.json", meta)
                tmp.rename(dest)
            if (
                read(dest / "transfer.json") != meta
                or read(dest / "export.json") != record
            ):
                raise ValueError("Stale export")
            print(arm, record["parameters"], record["bytes"], flush=True)


def done(arm):
    return ROOT / name(arm) / "complete.json"


def verify(arm):
    folder = LAB / name(arm)
    m = read(folder / "transfer.json")
    exported = read(folder / "export.json")
    if (
        m["spec"] != spec()
        or m["arm"] != arm
        or m["model"] != exported["digest"]
        or exported["parameters"] != m["spec"]["parameters"]
        or set(m["norms"]) != (set() if arm == "plain" else set(SITES))
    ):
        raise ValueError("Inconsistent transplant")
    return m


def evaluate(arm):
    from portable_reasoning import verified_inputs
    from reasoning_guard import original_id

    engine, fp = load_checked(name(arm))
    record = verify(arm)
    if fp != record["model"]:
        raise ValueError("Incorrect load")
    if arm == "plain":
        original_id(engine, "student")
    verified_inputs(engine.tok)
    responses = collect(engine, name(arm), fp, FINAL, "direct")
    if fingerprint(engine.model) != fp:
        raise ValueError("Modified transplant")
    write(
        done(arm), {"model": fp, "spec": digest(record), "answers": digest(responses)}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=["build", *ARMS])
    a = p.parse_args()
    if a.arm == "build":
        build()
    else:
        evaluate(a.arm)
