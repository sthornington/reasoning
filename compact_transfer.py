"""Cross a frozen attention edit with a controlled change of feed-forward width."""

import argparse
import hashlib
import json
import math
import shutil

from binding_portable import native_identity
from condition_study import edited, source
from inquiry import write
from skills_probe import LAB
from width_study import ROOT as WIDTH
from width_study import SEEDS, read
from width_study import label as width_label

ROOT = WIDTH / "compact"
RESTORE = {"protect": "same", "nearzero": "sameweak", "sitecontrol": "samerandom"}
PATH_EDITS = {
    "path": "Integrated margin",
    "pathweak": "Weak margin",
    "pathrandom": "Random margin",
}
DISTILL = {
    prefix + kind: (base, kind)
    for base, prefix in (("joint", ""), ("thin", "thin"))
    for kind in ("mentor", "direct", "randomheads", "oracle")
}
VOCABULARY = {
    "vocabmentor": "mentor",
    "vocabdirect": "direct",
    "vocabrandom": "randomheads",
    "vocabkey": "oracle",
}
DISTILL.update({arm: DISTILL[base] for arm, base in VOCABULARY.items()})
# Each change has a same-width control and an independently verified ancestor.
RECIPES = {
    "joint": ("graft", 5120, "conditional", "Transfer · 5120"),
    "protect": ("graft", 5120, "conditional", "Mapped blocks · 5120"),
    "nearzero": ("graft", 5120, "conditional", "Weak blocks · 5120"),
    "sitecontrol": ("graft", 5120, "conditional", "Random blocks · 5120"),
    "reader": ("reader", 5120, "conditional", "Reader · 5120"),
    "random": ("placebo", 5120, "conditional", "Random donor · 5120"),
    "thin": ("graft", 3072, "conditional", "Transfer · 3072"),
    "null": ("graft", 3072, "permuted", "Shuffled selection · 3072"),
    "thinreader": ("reader", 3072, "conditional", "Reader · 3072"),
    "thinrandom": ("placebo", 3072, "conditional", "Random donor · 3072"),
    **{
        k: ("graft", 5120, "conditional", f"{label} · 5120")
        for k, label in PATH_EDITS.items()
    },
}
for variant, (base, kind) in DISTILL.items():
    donor, width, method, _ = RECIPES[base]
    title = {
        "mentor": "Deliberating teacher",
        "direct": "Direct teacher",
        "randomheads": "Deliberating · random heads",
        "oracle": "Answer keys",
    }[kind]
    if variant in VOCABULARY:
        title = "Full vocabulary · " + title
    RECIPES[variant] = (donor, width, method, f"{title} · {width}")


def model(seed, arm):
    if seed not in SEEDS or arm not in RECIPES:
        raise ValueError("Unknown compression")
    return f"compact_{seed}_{arm}"


def models(seed):
    return {model(seed, k): f"{v[-1]} · {seed}" for k, v in RECIPES.items()}


def inputs(seed, arm):
    kind, size, method, _ = RECIPES[arm]
    return source(seed) if kind == "reader" else edited(seed, kind), width_label(
        seed, size, method
    )


def spec(seed, arm):
    donor, body = inputs(seed, arm)
    a, b = (read(LAB / n / "width.json") for n in (donor, body))
    if (
        a["parent"] != b["parent"]
        or b["width"] != RECIPES[arm][1]
        or b["method"] != RECIPES[arm][2]
    ):
        raise ValueError("Incompatible feed-forward source")
    info = {
        "donor": donor,
        "body": body,
        "parent": a["parent"],
        "seed": seed,
        "arm": arm,
        "fingerprints": {
            n: read(LAB / n / "export.json")["digest"] for n in (donor, body)
        },
    }
    if arm in RESTORE:
        from compact_map import checked_map
        from skills_probe import digest

        scan = checked_map(seed)
        info["scan"] = digest(scan)
        info["restore"] = sorted(scan["arms"][RESTORE[arm]])
    if arm in PATH_EDITS:
        from eligibility_path import checked
        from skills_probe import digest

        scan = checked(seed)
        info["scan"] = digest(scan)
        info["restore"] = sorted(scan["arms"][arm])
    if arm in DISTILL:
        from compact_mentor import training_spec

        info["training"] = training_spec(seed, arm)
    return info


def header(stream):
    size = int.from_bytes(stream.read(8), "little")
    if not 0 < size < 16 * 1024**2:
        raise ValueError("Invalid header")
    raw = stream.read(size)
    items = json.loads(raw)
    items.pop("__metadata__", None)
    base = 8 + size
    offsets = []
    for v in items.values():
        left, right = v["data_offsets"]
        if (
            v["dtype"] != "BF16"
            or not 0 <= left < right
            or right - left != math.prod(v["shape"]) * 2
        ):
            raise ValueError("Unexpected tensor encoding")
        offsets.append((left, right))
    cursor = 0
    for a, b in sorted(offsets):
        if a != cursor:
            raise ValueError("Unexpected tensor overlap")
        cursor = b
    if stream.seek(0, 2) != base + cursor:
        raise ValueError("Truncated input")
    return base, items


def merge(donor, body, destination, expected, depth=26, restore=()):
    """Read original files only. Stream at most two MiB of BF16 data at a time."""
    if destination.exists() or donor == body:
        raise ValueError("Need distinct files and a new destination")
    with donor.open("rb") as a, body.open("rb") as b, destination.open("xb") as out:
        offset_a, left = header(a)
        offset_b, right = header(b)
        if set(left) != set(right):
            raise ValueError("Different tensor sets")
        attention = {
            f"model.layers.{i}.self_attn.{k}_proj.weight"
            for i in range(depth)
            for k in "qvo"
        }
        mlps = {
            f"model.layers.{i}.mlp.{k}_proj.weight"
            for i in range(depth)
            for k in ("gate", "up", "down")
        }
        if not (attention | mlps) <= set(right):
            raise ValueError("Missing projection")
        restored = {
            f"model.layers.{i}.mlp.{k}_proj.weight"
            for i in restore
            for k in ("gate", "up", "down")
        }
        if len(restored) != 3 * len(restore) or not restored <= mlps:
            raise ValueError("Unknown or repeated restoration")
        if any(left[k]["shape"] != right[k]["shape"] for k in restored):
            raise ValueError("Restored blocks must preserve the byte budget")
        b.seek(0)
        out.write(b.read(offset_b))
        hashes = [hashlib.sha256() for _ in range(3)]
        for key in sorted(right):
            if key not in mlps and left[key]["shape"] != right[key]["shape"]:
                raise ValueError("Only feed-forward width may differ")
            for h in hashes:
                h.update(key.encode())
            a1, a2 = left[key]["data_offsets"]
            b1, b2 = right[key]["data_offsets"]
            a.seek(offset_a + a1)
            b.seek(offset_b + b1)
            out.seek(offset_b + b1)
            for j in range(0, max(a2 - a1, b2 - b1), 2**20):
                x = a.read(max(0, min(2**20, a2 - a1 - j)))
                y = b.read(max(0, min(2**20, b2 - b1 - j)))
                if key not in attention and key not in mlps and x != y:
                    raise ValueError("Unrelated weights differ")
                z = x if key in attention or key in restored else y
                for h, t in zip(hashes, (x, y, z), strict=True):
                    h.update(t)
                out.write(z)
    identity = [h.hexdigest() for h in hashes]
    if (
        identity[:2] != list(expected)
        or identity[2] in expected
        or native_identity(destination) != identity[2]
    ):
        raise ValueError("Unexpected source or written tensor fingerprint")
    return identity[2]


def build(seed, arm):
    info = spec(seed, arm)
    if arm in DISTILL:
        from compact_mentor import train

        return train(seed, arm, info)
    name = model(seed, arm)
    tmp = LAB / (name + ".partial")
    target = tmp / "model"
    target.mkdir(parents=True, exist_ok=True)
    a, b = (LAB / info[k] / "model" for k in ("donor", "body"))
    configs = [read(d / "config.json") for d in (a, b)]
    for k in set(configs[0]) | set(configs[1]):
        if k not in ("architectures", "intermediate_size", "ffn_widths") and configs[
            0
        ].get(k) != configs[1].get(k):
            raise ValueError("Unrelated configuration difference")
    for f in (
        "tokenizer_config.json",
        "tokenizer.json",
        "generation_config.json",
        "chat_template.jinja",
        "config.json",
    ):
        if f != "config.json" and (a / f).read_bytes() != (b / f).read_bytes():
            raise ValueError("Tokenizer or response configuration changed")
        shutil.copyfile(b / f, target / f)
    fname = "model.safetensors"
    temp = tmp / "stream.partial"
    temp.unlink(missing_ok=True)
    fingerprint = merge(
        a / fname,
        b / fname,
        temp,
        info["fingerprints"].values(),
        restore=info.get("restore", ()),
    )
    layout = read(b.parent / "width.json")
    expected = read(b.parent / "export.json")
    if (
        temp.stat().st_size != expected["bytes"]
        or layout["parameters"] != expected["parameters"]
    ):
        raise ValueError("Physical size mismatch")
    temp.replace(target / fname)
    write(tmp / "export.json", {**expected, "digest": fingerprint})
    write(tmp / "width.json", layout)
    write(tmp / "compact.json", info)
    tmp.rename(LAB / name)
    print(name, expected["parameters"], expected["bytes"], flush=True)


def verify(name):
    _, seed, arm = name.split("_")
    info = spec(int(seed), arm)
    if read(LAB / name / "compact.json") != info:
        raise ValueError("Changed transfer")
    export = read(LAB / name / "export.json")
    prior = read(LAB / info["body"] / "export.json")
    if (
        any(export[k] != prior[k] for k in ("bytes", "parameters"))
        or export["digest"] in info["fingerprints"].values()
    ):
        raise ValueError("Wrong transfer size or identity")
    if arm in DISTILL:
        from compact_mentor import check_export

        check_export(name, info["training"], export)
    return export["digest"]


def probes(seed):
    import condition_map
    import dispatch_probe

    for label, module, info in [
        ("applicability", condition_map, condition_map.meta),
        ("lookup", dispatch_probe, dispatch_probe.identity),
    ]:
        data = read(module.ROOT / str(seed) / "scan.json")
        if data["meta"] != info(seed):
            raise ValueError("Different calibration for compressed probe")
        yield label, module, data


def intervene(engine, seed, name, identity):
    """Replay fixed sites on both replicated grids after the physical reduction."""
    import torch

    from binding_probe import gated
    from core_fit import layers_of
    from dispatch_probe import changes
    from host_snapshot import fingerprint
    from skills_probe import digest

    record = {"model": identity}
    with torch.no_grad():
        for label, module, scan in probes(seed):
            batches = module.prepare(engine.tok, "replicate")
            base = module.measure(engine, batches)
            result = {"scan": digest(scan), "baseline": base.tolist()}
            for arm in ("selected", "random", "reverse"):
                scales = changes(scan["sites"][arm], "cuda")
                with gated(layers_of(engine), scales):
                    delta = module.measure(engine, batches) - base
                if not torch.isfinite(delta).all() or not torch.equal(
                    base, module.measure(engine, batches)
                ):
                    raise RuntimeError("Inconsistent head restoration")
                result[arm] = delta.tolist()
                print(label, arm, delta.mean(0).tolist(), flush=True)
            record[label] = result
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Changed parameters during probe")
    write(ROOT / name / "intervention.json", record)


def evaluate(seed, arm):
    from condition_study import evaluate as condition
    from dispatch_study import ROOT as LOOKUP
    from dispatch_study import evaluate as dispatch
    from dispatch_study import protocol as dispatch_protocol
    from policy_eval import evaluate as policy
    from route_transfer import load_checked

    name = model(seed, arm)
    identity = verify(name)
    engine, fp = load_checked(name)
    if identity != fp:
        raise ValueError("Reloaded different weights")
    if arm in RESTORE:
        from compact_map import replay

        replay(engine, seed, RESTORE[arm])
    if arm in PATH_EDITS:
        from eligibility_path import replay as verify_path

        verify_path(engine, seed, arm)
    if arm in DISTILL:
        from compact_mentor import replay as validate_training

        validate_training(engine, name, identity)
    condition(engine, name, identity, "test", "direct")
    dispatch(engine, name, "test", identity)
    intervene(engine, seed, name, identity)
    policy(engine, name, identity)
    write(
        LOOKUP / name / "complete.json",
        {"model": identity, "tests": [dispatch_protocol("test")]},
    )


def jobs(seed, arms):
    from campaign import Work
    from condition_map import ROOT as CONDITION
    from dispatch_study import ROOT as LOOKUP
    from policy_public import job as public
    from tool_slots import job as slots

    for arm in arms:
        name = model(seed, arm)
        donor, body = inputs(seed, arm)
        record = LAB / name / "compact.json"
        deps = [LAB / donor / "export.json", LAB / body / "width.json"]
        runner = "python3"
        if arm in RESTORE:
            deps.append(ROOT / str(seed) / "blocks.json")
        if arm in PATH_EDITS:
            from eligibility_path import location

            deps.append(location(seed))
        if arm in DISTILL:
            from condition_study import MODES, file

            runner = "./torch-run"
            deps.extend(
                [
                    LOOKUP / model(seed, DISTILL[arm][0]) / "complete.json",
                    CONDITION / str(seed) / "scan.json",
                ]
            )
            deps.extend(file("teacher", "fit", m) for m in MODES)
        yield Work(
            "assemble-" + name,
            record,
            (runner, "compact_transfer.py", str(seed), arm),
            tuple(deps),
        )
        yield Work(
            "reload-" + name,
            LOOKUP / name / "complete.json",
            ("./torch-run", "compact_transfer.py", str(seed), arm, "--evaluate"),
            (
                record,
                CONDITION / str(seed) / "scan.json",
                LOOKUP / str(seed) / "scan.json",
            ),
        )
        yield public(name)
        yield slots(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("arm", choices=RECIPES)
    p.add_argument("--evaluate", action="store_true")
    args = p.parse_args()
    (evaluate if args.evaluate else build)(args.seed, args.arm)
