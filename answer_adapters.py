"""Use the same standalone evaluations for all narrow answer edits."""

import answer_route as pairs
import digit_edit as units
import digit_export as hybrid
import gate_export as axis

FILES = {**pairs.FILES, **units.FILES, **hybrid.FILES, **axis.FILES}
PARENT, ROOT, b = pairs.PARENT, pairs.ROOT, pairs.b


def source(k):
    if k not in FILES:
        raise ValueError("Unrecognized answer edit")
    if k in axis.FILES:
        return axis
    if k in hybrid.FILES:
        return hybrid
    return pairs if k in pairs.FILES else units


def info(k):
    if k in hybrid.FILES:
        return hybrid.checked(k)["edits"][k]
    return source(k).checked()["edits"][k]


def path(k):
    return source(k).path(k)


def base(k):
    source(k)
    return hybrid.model(k) if k in hybrid.FILES else b.path(b.BASE)


def executable(k):
    return hybrid.layer_runtime.SERVER if k in hybrid.FILES else None


def deployment(k):
    item = info(k)
    if k in hybrid.FILES:
        return {
            "model": item["model"],
            "adapter": item["sha256"],
            "runtime": hybrid.layer_runtime.checked(),
        }
    return {"model": b.config()["narrow"], "adapter": item["sha256"]}
