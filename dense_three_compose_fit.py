"""Join disjoint lookup and identifier changes and verify both orders byte for byte."""

from pathlib import Path

import dense_three_axis_fit as card
import dense_three_request_fit as search
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = search.ROOT / "compose"
READY = ROOT / "weights.json"
t, cross, parent, tr = search.t, search.cross, search.parent, search.tr
BASE, RESET = search.BASE, search.RESET
REQUEST, IDENTIFIER = search.COMBINED, card.ORDINARY
PLAIN, BOTH, REVERSE = EDITS = ("plain", "composed", "opposite")
ORDER = (BASE, REQUEST, IDENTIFIER, *EDITS, RESET)
pack = card.key.donor
SOURCES = {
    PLAIN: card.key.path(card.key.PLAIN),
    BOTH: card.path(IDENTIFIER),
    REVERSE: card.path(card.REVERSE),
}


def path(arm):
    if arm in (BASE, REQUEST, RESET):
        return search.path(arm)
    if arm == IDENTIFIER:
        return card.path(arm)
    if arm not in EDITS:
        raise ValueError("Unknown composed edit")
    return ROOT / (arm + ".bin")


def config():
    protected = card.checked()["files"]
    return {
        "driver": checksum(SCRIPT),
        "parent": search.config()["parent"],
        "edits": [
            read(p)["digest"] for p in (search.READY, card.READY, card.key.READY)
        ],
        "requests": search.checked()["files"][REQUEST],
        "keys": {
            PLAIN: card.key.checked()["files"][card.key.PLAIN],
            BOTH: protected[IDENTIFIER],
            REVERSE: protected[card.REVERSE],
        },
    }


def join(base, requests, selector, left, right):
    if (
        not 0 <= left < right <= len(base)
        or len(base) != len(requests)
        or len(base) != len(selector)
        or base[left:right] != requests[left:right]
        or base[:left] != selector[:left]
        or base[right:] != selector[right:]
        or base == requests
        or base == selector
    ):
        raise ValueError("Non-disjoint edits")
    result = requests[:left] + selector[left:right] + requests[right:]
    reverse = bytes(
        s if p == b else p for b, p, s in zip(base, requests, selector, strict=True)
    )
    if reverse != result:
        raise ValueError("Order-dependent join")
    return result


def render(cfg):
    base = path(BASE).read_bytes()
    requests = path(REQUEST).read_bytes()
    if (
        checksum(path(BASE)) != cfg["parent"]
        or checksum(path(REQUEST)) != cfg["requests"]
        or card.path(card.BASE).read_bytes() != base
        or len(base) != 934940
    ):
        raise ValueError("Mismatched deployment")
    left, right = pack.bounds(base)
    files = {REQUEST: requests, IDENTIFIER: path(IDENTIFIER).read_bytes()}
    for arm, source in SOURCES.items():
        if checksum(source) != cfg["keys"][arm]:
            raise ValueError("Changed identifier weights")
        files[arm] = join(base, requests, source.read_bytes(), left, right)
    return files


def checked(file=READY):
    cfg = config()
    doc = t.j.c.load(file, cfg)
    files = render(cfg)
    if (
        set(files) != set(doc["files"])
        or len({cfg["parent"], *doc["files"].values()}) != len(files) + 1
    ):
        raise ValueError("Missing control")
    for arm, raw in files.items():
        if path(arm).read_bytes() != raw or checksum(path(arm)) != doc["files"][arm]:
            raise ValueError("Changed composite")
    return doc


def run():
    if READY.is_file():
        return checked()
    cfg = config()
    files = render(cfg)
    ROOT.mkdir(parents=True, exist_ok=True)
    for arm in EDITS:
        path(arm).write_bytes(files[arm])
    t.j.c.save(READY, cfg, {"files": {k: checksum(path(k)) for k in files}}, checked)
    print("Verified independent and composed edits", len(files), flush=True)


def job():
    from campaign import Work

    return Work(
        "compose-card-lookup",
        READY,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (card.READY, search.READY, card.key.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
