"""Fit a teacher-screened rank-one update in the student's own attention coordinates."""

import math
from statistics import fmean

import rule_vote_edit as edit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

v, f = edit.v, edit.f
PARENT = edit.PARENT
ROOT = edit.ROOT / "cross" / "depth" / "rank"
DONE = ROOT / "fit.json"
PASS = ROOT / "export.json"
ARMS = ("attn-one", "attn-double", "attn-reverse", "attn-quiet")
reset = "attn-restored"
CONTROLS = {a: (PARENT, *(b for b in ARMS if b != a)) for a in ARMS}
RIDGE = 0.001
PARAMS = 4096 + 3072


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown attention edit")
    return ROOT / (arm + ".gguf")


def model(arm):
    path(arm)
    return v.BASE


def job():
    import rule_vote_finish as fin
    import rule_vote_keys as k
    from campaign import Work

    return Work(
        "vote-attention-fit",
        DONE,
        ("./torch-run", "rule_vote_rank.py"),
        (
            k.DONE,
            k.swap.DONE,
            fin.marker("teacher", "deliberating"),
            fin.marker("parent", "direct"),
        ),
    )


def selection(teacher, student, base, swaps):
    target = [
        i
        for i in range(13, 216, 18)
        if {i, i + 1} <= teacher
        and i + 1 in student
        and i not in student
        and f.winner(base[i]) == v.YES
        and f.winner(base[i + 1]) == v.NO
    ]
    effects = [
        [f.margin(base[i]) - f.margin(swaps[str(s)][str(i)]) for i in target]
        for s in (46, 14)
    ]
    pos = sum(u > 0 for u in effects[0])
    means = [fmean(a) if a else None for a in effects]
    return {
        "indices": target,
        "lowered": pos,
        "means": means,
        "passed": len(target) >= 3 and 2 * pos > len(target) and means[0] > means[1],
    }


def config():
    import rule_vote_finish as fin
    import rule_vote_keys as k

    return {
        "version": 1,
        "parent": PARENT,
        "keys": digest(read(k.DONE)),
        "exchange": read(k.swap.DONE)["digest"],
        "teacher": read(fin.marker("teacher", "deliberating"))["digest"],
        "student": read(fin.marker("parent", "direct"))["digest"],
        "ridge": RIDGE,
        "arms": list(ARMS),
        "sites": list(k.SITES),
        "alpha": 8.0,
    }


def screen():
    import rule_vote_finish as fin
    import rule_vote_keys as k

    teacher = fin.checked("teacher", "deliberating")[0][0]["Replies"]
    (student, _), answers = fin.checked("parent", "direct")
    yes = {
        i
        for i, (text, _, done) in enumerate(answers["replies"])
        if done and text.strip().split()[:1] == ["YES"]
    }
    base = k.gpu.checked("parent")["cross"]
    test = selection(teacher, student["Replies"], base, k.swap.checked()["scores"])
    if not set(test["indices"]) <= yes:
        raise ValueError("Student decision and single-prompt probe disagree")
    return test


def solve(x, y):
    import numpy as np

    gram = x @ x.T
    penalty = RIDGE * gram.trace() / len(y)
    if not penalty > 0:
        raise ValueError("Invalid attention energy")
    gram.flat[:: len(y) + 1] += penalty
    return x.T @ np.linalg.solve(gram, y)


def factors(indices):
    import numpy as np

    import rule_vote_keys as k

    if (
        not indices
        or not set(indices) <= set(range(13, 216, 18))
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Bad training split")
    trace = np.memmap(k.tr.TRACE, mode="r", dtype="<f4", shape=(432, k.tr.STRIDE // 4))
    h = trace[:216, : 52 * 3072].reshape(216, 52, 3072)
    key = np.memmap(k.TRACE, mode="r", dtype="<f4", shape=(456, k.STRIDE // 4))
    x = key[:240, : 4 * k.WIDTH].reshape(240, 2, 2, k.WIDTH)
    idx = np.asarray(indices)

    def delta(i):
        return h[i, 46].astype("d") - h[i, 45]

    u = (delta(idx + 1) - delta(idx)).mean(axis=0)
    y = np.zeros(480)
    y[2 * idx + 1] = 1.0
    norm = None
    for site, strength in ((23, 1), (23, 2), (23, -1), (7, 1)):
        inputs = x[:, k.SITES.index(site)].reshape(480, k.WIDTH).astype("d")
        a = solve(inputs, y)
        if norm is None:
            norm = np.linalg.norm(a)
        a *= norm / np.linalg.norm(a)
        a = np.ascontiguousarray(a[None, :], dtype="f2")
        b = np.ascontiguousarray((strength / 8.0) * u[:, None], dtype="f2")
        pred = inputs @ a[0].astype("d")
        yield (
            site,
            a,
            b,
            {
                "layer": site,
                "strength": strength,
                "norm": float(
                    8 * np.linalg.norm(a.astype("d")) * np.linalg.norm(b.astype("d"))
                ),
                "target": float(pred[y == 1].mean()),
                "other_rms": float(np.sqrt(np.mean(pred[y == 0] ** 2))),
            },
        )


def export(dest, site, a, b):
    import numpy as np

    import bit_tensors
    import rule_vote_keys as k

    gg = bit_tensors.library()
    original = gg.GGUFReader(str(v.ADAPTER))
    matrices = {t.name: t.data.copy() for t in original.tensors}
    if (
        len(matrices) != 32
        or float(original.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8
    ):
        raise ValueError("Wrong adapter")
    if a.shape != (1, k.WIDTH) or b.shape != (3072, 1) or site not in k.SITES:
        raise ValueError("Wrong rank")
    for name, value in (("a", a), ("b", b)):
        if (
            not np.isfinite(value).all()
            or not np.any(value)
            or value.dtype != np.float16
        ):
            raise ValueError("Invalid factors")
        matrices[f"blk.{site}.attn_output.weight.lora_{name}"] = value
    save_adapter(gg, dest, matrices, 34)


def save_adapter(gg, dest, matrices, count):
    tmp = dest.with_suffix(".pending")
    writer = gg.GGUFWriter(str(tmp), "mistral3")
    writer.add_type(gg.GGUFType.ADAPTER)
    writer.add_string(gg.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gg.Keys.Adapter.LORA_ALPHA, 8.0)
    for name, value in matrices.items():
        writer.add_tensor(name, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    fresh = gg.GGUFReader(str(tmp))
    data = {t.name: t.data for t in fresh.tensors}
    if (
        len(data) != count
        or data.keys() != matrices.keys()
        or float(fresh.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8
        or any(
            data[n].shape != w.shape or data[n].tobytes() != w.tobytes()
            for n, w in matrices.items()
        )
    ):
        raise ValueError("Changed weights after reload")
    tmp.replace(dest)


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed rank fit")
    if not data["screen"]["passed"]:
        if data["files"]:
            raise ValueError("Edit after failed screen")
        return data
    files = data["files"]
    base = read(v.p.DONE)["data"]["files"][PARENT]
    if set(files) != set(ARMS) or len({x["sha256"] for x in files.values()}) != 4:
        raise ValueError("Missing or duplicated edit")
    for arm, (layer, strength) in zip(
        ARMS, ((23, 1), (23, 2), (23, -1), (7, 1)), strict=True
    ):
        x = files[arm]
        if (
            x["model"] != base["model"]
            or x["widths"] != base["widths"]
            or x["sha256"] != checksum(path(arm))
            or x["parameters"] != base["parameters"] + PARAMS
            or x["adapter"] != path(arm).stat().st_size
            or x["bytes"] != v.BASE.stat().st_size + x["adapter"]
            or x["bytes"] < base["bytes"] + PARAMS * 2
            or (x["layer"], x["strength"]) != (layer, strength)
            or not 0 < x["norm"] < math.inf
            or not math.isclose(
                x["norm"], files[ARMS[0]]["norm"] * abs(strength), rel_tol=0.001
            )
        ):
            raise ValueError("Wrong file, cost or norm")
    return data


def run():
    import rule_vote_keys as k

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    k.checked()
    k.d.checked()
    base = v.p.records()["files"][PARENT]
    if checksum(v.ADAPTER) != base["sha256"] or checksum(v.BASE) != base["model"]:
        raise ValueError("Original file changed")
    gate = screen()
    print(
        "Teacher screened",
        len(gate["indices"]),
        gate["lowered"],
        gate["means"],
        gate["passed"],
    )
    data = {"screen": gate, "files": {}}
    if gate["passed"]:
        for arm, (site, a, b, diag) in zip(ARMS, factors(gate["indices"]), strict=True):
            export(path(arm), site, a, b)
            size = path(arm).stat().st_size
            data["files"][arm] = {
                **diag,
                "model": base["model"],
                "widths": base["widths"],
                "sha256": checksum(path(arm)),
                "parameters": base["parameters"] + PARAMS,
                "adapter": size,
                "bytes": size + v.BASE.stat().st_size,
            }
            print(arm, diag, size)
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)
    if gate["passed"]:
        write(PASS, {"digest": digest(data)})


if __name__ == "__main__":
    run()
