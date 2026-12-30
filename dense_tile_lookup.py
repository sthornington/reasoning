"""Replay the crossed feed-forward weights on independent tool actions."""

import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_tile_tail as tail
from binding_portable import checksum
from width_study import read

b, t = tail.b, tail.t
MODE = t.v.TOOLS
RESET = "restore"
ORDER = (*tail.ARMS, RESET)
ROOT = tail.ROOT / "actions"


def marker(key):
    if key not in ORDER:
        raise ValueError("Unknown exchange")
    return ROOT / (key + ".json")


def config(key, mode=MODE):
    marker(key)
    if mode != MODE:
        raise ValueError("Expected direct tool test")
    src = t.config(b.BASE, mode)
    if src["adapter"] is not None or src["mode"] != "direct":
        raise ValueError("Wrong starting deployment")
    file = t.marker(b.BASE, mode)
    sha = src["model"]
    if key != RESET:
        file = tail.marker(key)
        sha = tail.verified(key)["model"]
    return {
        **src,
        "driver": checksum(Path(__file__)),
        "role": "lookup-" + key,
        "source": checksum(file),
        "model": sha,
    }


def checked(key, mode=MODE, file=None):
    doc = read(file or marker(key))
    scores = t.t.groups(doc, config(key, mode))
    if key == RESET:
        t.checked(b.BASE, mode)
        parent = read(t.marker(b.BASE, mode))
        if t.t.replay(doc, "direct") != t.t.replay(parent, "direct"):
            raise ValueError("Tool trajectories did not replay")
    return scores


def run(key):
    dest = marker(key)
    if dest.exists():
        return checked(key)
    ROOT.mkdir(exist_ok=True, parents=True)
    offsets = tail.checked()["offsets"]
    models = b.files()["models"]
    with TemporaryDirectory(dir=ROOT) as tmp:
        staged = dest.with_suffix(".checked.json")
        if key == RESET:
            path = b.path(b.BASE)
        else:
            first, last = tail.ARMS[key]
            path = Path(tmp) / "cross.gguf"
            shutil.copyfile(b.path(first), path)
            if (
                checksum(path) != models[first]
                or checksum(b.path(last)) != models[last]
            ):
                raise ValueError("Unexpected model pair")
            tail.swap(path, b.path(last), offsets)
        t.t.evaluate(key, MODE, path, staged, None, config, checked)
        if key != RESET:
            tail.swap(path, b.path(first), offsets)
            if (
                checksum(path) != models[first]
                or checksum(b.path(last)) != models[last]
            ):
                raise ValueError("Failed to restore original deployments")
        checked(key, MODE, staged)
        staged.replace(dest)


def jobs():
    from campaign import Work

    prior = t.marker(t.RESET, MODE)
    for key in ORDER:
        deps = [prior, t.marker(b.BASE, MODE), tail.READY]
        if key != RESET:
            deps.append(tail.marker(key))
        yield Work(
            "tiles-lookup-" + key,
            marker(key),
            (*tail.c.d.job().command[:-2], "dense_tile_lookup.py", key),
            tuple(deps),
        )
        prior = marker(key)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
