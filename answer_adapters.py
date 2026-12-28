"""Use the same standalone evaluations for all narrow answer edits."""

import answer_route as pairs
import digit_edit as units

FILES = {**pairs.FILES, **units.FILES}
PARENT, ROOT, b = pairs.PARENT, pairs.ROOT, pairs.b


def source(k):
    if k not in FILES:
        raise ValueError("Unrecognized answer edit")
    return pairs if k in pairs.FILES else units


def info(k):
    return source(k).checked()["edits"][k]


def path(k):
    return source(k).path(k)
