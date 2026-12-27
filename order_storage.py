"""Inspect each Q4 tensor in original coordinates, independently of inference."""

import argparse
import math
import os
import random

import channel_order as c
import order_deploy as deploy
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

SEED = 927203
SAMPLE = 32


def marker(arm):
    return c.BASE / "storage" / (arm + ".json")


def spec(arm, study):
    return {
        "source": deploy.pr.export_info(c.SOURCE, "BF16")["sha256"],
        "control": deploy.pr.export_info(c.SOURCE, deploy.FMT)["sha256"],
        "target": deploy.config(arm, deploy.FMT, study)["model"],
        "map": digest(study),
        "sample": SAMPLE,
        "seed": SEED,
    }


def tensor_map(name, fmt, fp):
    from gguf import GGUFReader

    file = c.LAB / name / "portable" / (fmt + ".gguf")
    if checksum(file) != fp:
        raise ValueError("GGUF changed")
    items = GGUFReader(str(file)).tensors
    result = {x.name: x for x in items}
    if len(items) != len(result) or len(result) != 236:
        raise ValueError("Unexpected tensor inventory")
    return result


def intact(order, size):
    chunks = [order[i : i + size] for i in range(0, len(order), size)]
    if (
        sorted(order) != list(range(len(order)))
        or len(order) % size
        or any(xs[0] % size or xs != list(range(xs[0], xs[0] + size)) for xs in chunks)
    ):
        raise ValueError("Quantization group was split")
    return [xs[0] // size for xs in chunks]


def blocks_equal(data, original, order, size):
    import numpy as np

    groups = intact(order, size)
    if data.ndim != 2 or original.shape != data.shape or data.shape[1] % len(groups):
        raise ValueError("Invalid block size")
    for start in range(0, len(data), 512):
        x = original[start : start + 512]
        y = x.reshape(len(x), len(groups), -1)[:, groups, :].reshape(x.shape)
        if not np.array_equal(y, data[start : start + 512]):
            return False
    return True


def run(arm):
    import numpy as np
    from gguf import dequantize

    study = c.check(read(c.MAP))
    meta = spec(arm, study)
    source = tensor_map(c.SOURCE, "BF16", meta["source"])
    original = tensor_map(c.SOURCE, deploy.FMT, meta["control"])
    model = (
        original
        if arm == "parent"
        else tensor_map(deploy.NAMES[arm], deploy.FMT, meta["target"])
    )
    if not source.keys() == original.keys() == model.keys():
        raise ValueError("Changed inventory")
    orders = c.rank(**study["scores"])
    order = orders[arm] if arm != "parent" else list(range(c.HIDDEN))
    inv = c.inverse(order)
    high = orders["contrast"][: c.SIZE]
    rng = random.Random(SEED)
    sums = np.zeros((2, 2), dtype=np.float64)
    counts = {"norm": 0, "output": 0, "input": 0}
    identical = 0
    for key in sorted(model):
        current, control, bf = model[key], original[key], source[key]
        if (
            current.tensor_type != control.tensor_type
            or current.data.shape != control.data.shape
        ):
            raise ValueError("Changed encoding")
        x = current.data.squeeze()
        y = control.data.squeeze()
        if key.endswith("_norm.weight"):
            counts["norm"] += 1
            if not np.array_equal(x, y[order]):
                raise ValueError("Changed norm")
        elif key.endswith(("attn_output.weight", "ffn_down.weight")):
            counts["output"] += 1
            if not np.array_equal(x, y[order]):
                raise ValueError("Changed output rows")
        else:
            counts["input"] += 1
            if arm in ("blocks", "parent"):
                if not blocks_equal(x, y, order, c.SIZE):
                    raise ValueError("Changed contents of intact block")
                identical += 1
            # Use identical row indices in every order, predetermined before inspection.
            rows = sorted(rng.sample(range(len(x)), SAMPLE))
            original_values = dequantize(bf.data[rows], bf.tensor_type).astype(
                np.float64
            )
            observed = dequantize(x[rows], current.tensor_type)[:, inv].astype(
                np.float64
            )
            error = observed - original_values
            for j, values in enumerate((error, original_values)):
                sums[0, j] += np.square(values).sum()
                sums[1, j] += np.square(values[:, high]).sum()
    result = {
        "spec": meta,
        "counts": counts,
        "checked_input": identical,
        "totals": sums.tolist(),
    }
    check(arm, study, result)
    write(marker(arm), result)
    print(arm, counts, identical, errors(result), flush=True)


def errors(data):
    return [100 * math.sqrt(e / x) for e, x in data["totals"]]


def check(arm, study, data):
    if (
        data["spec"] != spec(arm, study)
        or data["counts"] != {"norm": 53, "input": 131, "output": 52}
        or data["checked_input"] != (131 if arm in ("blocks", "parent") else 0)
        or len(data["totals"]) != 2
        or not all(math.isfinite(v) and v > 0 for pair in data["totals"] for v in pair)
    ):
        raise ValueError("Invalid storage audit")
    return errors(data)


def jobs():
    from campaign import Work

    for arm in deploy.NAMES:
        yield Work(
            "stream-storage-" + arm,
            marker(arm),
            (
                "docker",
                "run",
                "--rm",
                "--network=none",
                "--memory=4g",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "PYTHONPATH=/work/.local/llama.cpp/gguf-py:/work/.local/gguf-deps",
                "-v",
                f"{os.getcwd()}:/work:ro",
                "-v",
                f"{os.getcwd()}/.local/results:/work/.local/results",
                "-w",
                "/work",
                "--entrypoint",
                "python3",
                os.environ.get("TORCH_IMAGE", "galaxy:26.11"),
                "order_storage.py",
                arm,
            ),
            (c.MAP, deploy.conversion(arm)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=deploy.NAMES)
    run(p.parse_args().arm)
