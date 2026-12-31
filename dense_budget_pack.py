"""Export narrower GGUF models without changing any surviving quantized codes."""

from pathlib import Path

import dense_budget_plan as alloc
from binding_portable import checksum
from width_study import read

p, c = alloc.p, alloc.c
s = p.s
ROOT = alloc.ROOT / "export"
DONE = ROOT / "files.json"
SLICED = "local-23"
KEYS = tuple(f"{k}-{n}" for n in alloc.BUDGETS for k in alloc.METHODS)
WIDE, RESTORE = "wide", "restore"
ARMS = (WIDE, *KEYS, SLICED, RESTORE)


def paths(k):
    if k in (WIDE, RESTORE):
        return s.files(s.WIDE)[0]
    if k == SLICED:
        return p.paths(p.rank.SLICED)
    if k not in KEYS:
        raise ValueError("Unknown layout")
    return ROOT / (k + ".gguf"), ROOT / (k + ".lora.gguf")


def cfg():
    return {
        "program": checksum(Path(__file__)),
        "directory": checksum(Path(p.__file__)),
        "allocations": read(alloc.DONE)["digest"],
        "parent": s.files(s.WIDE)[1],
    }


def write(gg, reader, info, path, adapter):
    import numpy as np

    widths = info["shape"]["widths"]
    header, sizes = p.resized(reader, widths, adapter)
    tmp = path.with_suffix(".writing")
    with tmp.open("wb") as out:
        out.write(header)
        for tensor in reader.tensors:
            j = p.section(tensor)
            data = tensor.data
            if j is not None:
                kept = info["keep"][j]
                if not adapter:
                    data = p.old.packed(tensor, alloc.SIZE)[kept]
                    if ".ffn_down." in tensor.name:
                        data = data.transpose(1, 0, 2)
                elif tensor.name.endswith("lora_a"):
                    data = data.reshape(4, alloc.SIZE, p.BLOCK)[:, kept, :]
            if (
                data.nbytes != sizes[tensor.name]
                or out.write(memoryview(np.ascontiguousarray(data)).cast("B"))
                != data.nbytes
            ):
                raise ValueError("Truncated deployment")
    after = gg.GGUFReader(str(tmp))
    if bytes(after.data[: after.data_offset]) != header:
        raise ValueError("Wrong directory")
    if not adapter:
        actual = after.fields["mistral3.feed_forward_length"].contents()
        if ([actual] * 26 if isinstance(actual, int) else list(actual)) != widths:
            raise ValueError("Changed architecture")
    for old, new in zip(reader.tensors, after.tensors, strict=True):
        if old.name != new.name or old.tensor_type != new.tensor_type:
            raise ValueError("Wrong encoding")
        j = p.section(old)
        if j is None or old.name.endswith("lora_b"):
            if not np.array_equal(old.data, new.data):
                raise ValueError("Unselected weight changed")
            continue
        indices = info["keep"][j]
        if adapter:
            expected = old.data.reshape(4, p.FULL)[:, alloc.g.m.columns(indices)]
            if not np.array_equal(new.data.reshape(4, widths[j]), expected):
                raise ValueError("Incorrect input factor order")
        else:
            src = p.old.packed(old, alloc.SIZE)
            dst = p.old.packed(new, len(indices))
            if any(
                not np.array_equal(src[i], value)
                for i, value in zip(indices, dst, strict=True)
            ):
                raise ValueError("Changed surviving codes")
    sha = checksum(tmp)
    if path.exists() and checksum(path) != sha:
        raise ValueError("Unexpected existing file")
    tmp.replace(path)
    return (
        sha,
        sum(int(v.n_elements) for v in after.tensors),
        after.data_offset - reader.data_offset,
    )


def checked(file=None):
    data = c.load(file or DONE, cfg())
    profiles = alloc.checked()
    if set(data) != set(KEYS):
        raise ValueError("Missing deployment")
    for k, item in data.items():
        design = profiles[k]["shape"]
        if (
            any(item[key] != v for key, v in design.items())
            or item["bytes"] != sum(f.stat().st_size for f in paths(k))
            or item["bytes"] - item["payload"] not in (0, 96, 128)
        ):
            raise ValueError("Different cost")
    return data


def verify(k):
    files = paths(k)
    if k in (WIDE, RESTORE):
        s.verify(s.WIDE)
        return {
            **s.files(s.WIDE)[1],
            "bytes": sum(f.stat().st_size for f in files),
            "parameters": p.BASE_PARAMS,
        }, files
    if k == SLICED:
        return p.verify(p.rank.SLICED), files
    data = checked()[k]
    if [checksum(f) for f in files] != [data["model"], data["adapter"]]:
        raise ValueError("Changed deployment")
    return data, files


def build():
    import bit_tensors

    if DONE.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    conf = cfg()
    plans = alloc.checked()
    gg = bit_tensors.library()
    orig = s.verify(s.WIDE)
    parents = [gg.GGUFReader(str(f)) for f in orig]
    result = {}
    for k in KEYS:
        files = paths(k)
        info = plans[k]
        base, adapter = [
            write(gg, src, info, file, bool(j))
            for j, (src, file) in enumerate(zip(parents, files, strict=True))
        ]
        size = sum(v.stat().st_size for v in files)
        if (
            base[1] + adapter[1] != info["shape"]["parameters"]
            or size != info["shape"]["payload"] + base[2]
            or adapter[2]
        ):
            raise ValueError("Physical cost mismatch")
        result[k] = {
            **info["shape"],
            "model": base[0],
            "adapter": adapter[0],
            "bytes": size,
        }
        print("Verified", k, base[1] + adapter[1], size, base[2], flush=True)
    if orig != s.verify(s.WIDE):
        raise ValueError("Parent changed")
    c.save(DONE, conf, result, checked)


def job():
    from campaign import Work

    return Work(
        "budget-export",
        DONE,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--budget-export"),
        (alloc.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
