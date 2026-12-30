"""Place the frozen search and self-distillation adapters in one rank-twelve file."""

import dense_output_fit as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t = fit.f.t
ZERO = "out-zero"
ORDER = (ZERO, *fit.ARMS)
DONE = fit.ROOT / "stacks.json"
PARAMS = 26 * 12 * (8448 + 3072)


def path(k):
    if k not in ORDER:
        raise ValueError("Unknown stack")
    return fit.ROOT / (k + "-tools.gguf")


def config():
    return {
        "version": 1,
        "output": read(fit.DONE)["digest"],
        "search": t.trained.checked()["plain"]["sha256"],
        "rank": 12,
        "layers": 26,
    }


def combine(tool, correction):
    import numpy as np

    result = {}
    for i in range(26):
        prefix = f"blk.{i}.ffn_down.weight.lora_"
        for side, axis in (("a", 0), ("b", 1)):
            key = prefix + side
            shape = (4, 8448) if axis == 0 else (3072, 4)
            extra = (8, 8448) if axis == 0 else (3072, 8)
            first = tool.get(key, np.zeros(shape, dtype="f2"))
            second = correction[key] if correction else np.zeros(extra, dtype="f2")
            if (
                first.shape != shape
                or second.shape != extra
                or first.dtype != "f2"
                or second.dtype != "f2"
            ):
                raise ValueError("Wrong input factors")
            if axis == 1:
                first = first * 2
            out = np.concatenate((first, second), axis=axis)
            if not np.isfinite(out).all() or out.dtype != "f2":
                raise ValueError("Broken stack")
            result[key] = np.ascontiguousarray(out)
    if (
        len(tool) != 32
        or not set(tool) <= set(result)
        or (correction and set(correction) != set(result))
    ):
        raise ValueError("Unknown weights")
    return result


def records(file=DONE):
    doc = read(file)
    values = doc["files"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(values)
        or set(values) != set(ORDER)
        or len({v["sha256"] for v in values.values()}) != len(ORDER)
        or len({v["bytes"] for v in values.values()}) != 1
    ):
        raise ValueError("Changed stack")
    for k, v in values.items():
        if (
            v["bytes"] != path(k).stat().st_size
            or v["bytes"] <= 2 * PARAMS
            or checksum(path(k)) != v["sha256"]
        ):
            raise ValueError("Invalid stacked adapter")
    return values


def run():
    import bit_tensors

    if DONE.exists():
        records()
        return
    fit.records()
    cfg = config()
    gg = bit_tensors.library()

    def load(file):
        q = gg.GGUFReader(str(file))
        if float(q.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8:
            raise ValueError("Unexpected source scale")
        return {v.name: v.data.reshape(v.data.shape[-2:]).copy() for v in q.tensors}

    tool = t.trained.path("plain")
    if checksum(tool) != cfg["search"]:
        raise ValueError("Changed search adapter")
    base = load(tool)
    files = {}
    for k in ORDER:
        matrices = combine(base, {} if k == ZERO else load(fit.path(k)))
        tmp = path(k).with_suffix(".pending")
        writer = gg.GGUFWriter(str(tmp), "mistral3")
        writer.add_type(gg.GGUFType.ADAPTER)
        writer.add_string(gg.Keys.Adapter.TYPE, "lora")
        writer.add_float32(gg.Keys.Adapter.LORA_ALPHA, 12.0)
        for name, arr in matrices.items():
            writer.add_tensor(name, arr)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        q = gg.GGUFReader(str(tmp))
        if (
            float(q.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 12
            or {v.name for v in q.tensors} != set(matrices)
            or any(v.data.tobytes() != matrices[v.name].tobytes() for v in q.tensors)
        ):
            raise ValueError("Mismatch after export")
        tmp.replace(path(k))
        files[k] = {"bytes": path(k).stat().st_size, "sha256": checksum(path(k))}
    if config() != cfg or checksum(tool) != cfg["search"]:
        raise ValueError("Input changed")
    fit.records()
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "files": files, "digest": digest(files)})
    records(tmp)
    tmp.replace(DONE)
    print("Verified", len(files), "stacks", files[ZERO]["bytes"], flush=True)


if __name__ == "__main__":
    run()
