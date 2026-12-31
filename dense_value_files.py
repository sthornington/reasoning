"""Resolve the physical files once and pin the comparison before drawing problems."""

from pathlib import Path

import dense_value_product as product
from binding_portable import checksum
from width_study import read

trial = product.trial
lesson = trial.lesson
c = lesson.c
COMPACT = lesson.layout.FILES
WIDE = lesson.cap.WIDE
JOINT, PRODUCT, CENTER, COMBINED = "joint", "product", "center", "combined"
FILES = (
    (WIDE, JOINT),
    *((k, arm) for arm in (JOINT, PRODUCT, COMBINED) for k in COMPACT),
)
ROOT = lesson.base.ROOT / "independent"
FROZEN = ROOT / "exports.json"
FIELDS = ("model", "adapter", "parameters", "bytes")


def resolve(k, arm):
    if (k, arm) in FILES or (k in COMPACT and arm == CENTER):
        if arm == JOINT:
            return trial, trial.initial(k)
        if arm == CENTER:
            return trial, trial.fit.CENTER
        return product, product.before(k) if arm == PRODUCT else product.fit.CENTER
    raise ValueError("Unknown deployment")


def prior(k, arm):
    module, key = resolve(k, arm)
    return module.marker(k, key)


def layout(k, arm):
    module, key = resolve(k, arm)
    plan, paths = module.setup(k, key)
    info = {field: plan[field] for field in FIELDS}
    doc = read(prior(k, arm))
    if (
        any(doc["config"][q] != info[q] for q in FIELDS)
        or doc["digest"] != lesson.base.digest(doc["data"])
        or len(paths) != 2
        or sum(f.stat().st_size for f in paths) != info["bytes"]
        or any(
            checksum(f) != info[q]
            for q, f in zip(("model", "adapter"), paths, strict=True)
        )
    ):
        raise ValueError("Evaluation weights differ from the registered trial")
    return info, paths


def cfg():
    return {
        "driver": checksum(Path(__file__)),
        "prior": [read(prior(k, a))["digest"] for k, a in FILES],
    }


def inspect_manifest(files):
    if set(files) != {f"{k}-{a}" for k, a in FILES}:
        raise ValueError("Missing file")
    if (
        len({v["adapter"] for v in files.values()}) != 7
        or len({v["model"] for v in files.values()}) != 5
    ):
        raise ValueError("Expected three original and two modified base models")
    for k in COMPACT:
        original, old, new = (
            files[k + "-" + arm] for arm in (JOINT, PRODUCT, COMBINED)
        )
        if (
            old["model"] != new["model"]
            or old["model"] == original["model"]
            or old["parameters"] != original["parameters"]
            or old["bytes"] != original["bytes"]
            or new["parameters"] != old["parameters"] + trial.fit.PARAMS
            or not old["bytes"] < new["bytes"] < files[WIDE + "-" + JOINT]["bytes"]
            or new["parameters"] >= files[WIDE + "-" + JOINT]["parameters"]
        ):
            raise ValueError("Changed comparison")
    return files


def frozen(path=FROZEN):
    return inspect_manifest(c.load(path, cfg()))


def freeze():
    ROOT.mkdir(exist_ok=True, parents=True)
    files = inspect_manifest({f"{k}-{arm}": layout(k, arm)[0] for k, arm in FILES})
    if not FROZEN.is_file():
        c.save(FROZEN, cfg(), files, frozen)
    if frozen() != files:
        raise ValueError("Changed weights since registration")
    print("Verified seven pinned deployments", flush=True)


def job():
    from campaign import Work

    return Work(
        "value-lock-weights",
        FROZEN,
        (".local/research-tools/bin/python", "-u", "dense_value_files.py"),
        tuple(prior(k, a) for k, a in FILES),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        freeze()
