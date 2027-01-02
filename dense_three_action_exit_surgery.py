"""Remove, isolate or refit a teacher-aligned subspace in the action weights."""

import math
import struct
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_action_exit_mentor as m
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
a, n, f = m.a, m.n, m.f
ROOT = m.ROOT / "surgery"
DONE = ROOT / "layers.json"
DROP, SHAM, MATCH, FLIP, ONLY, FIT, CONTROL = ARMS = (
    "drop",
    "random",
    "norm",
    "reverse",
    "only",
    "repair",
    "random-repair",
)


def head(d, arm):
    if d not in a.DEPTHS or arm not in ARMS:
        raise ValueError("Invalid lesion")
    return ROOT / f"{arm}-{d}.head"


def config():
    f.checked(f.POOL)
    return {
        "script": checksum(SCRIPT),
        "fit": read(f.marker(f.POOL))["digest"],
        "radius": f.ALPHA,
    }


def edits(x, y, w, signal, sham):
    import numpy as np

    if (
        signal.shape != sham.shape
        or signal.shape[0] != 3
        or not all(
            np.allclose(u @ u.T, np.eye(3), rtol=0, atol=1e-8) for u in (signal, sham)
        )
    ):
        raise ValueError("Unmatched intervention ranks")
    mu = x.mean(0)
    core = w[:, :-1]
    z = x - mu
    remaining = y - m.predict(x, w)

    def fit(u):
        features = z @ u.T
        return np.linalg.solve(
            features.T @ features + f.ALPHA * np.eye(len(u)), features.T @ remaining
        ).T

    part = core @ signal.T
    control = core @ sham.T
    if min(np.linalg.norm(part), np.linalg.norm(control)) <= 1e-10:
        raise ValueError("Empty subspace")
    ratio = np.linalg.norm(part) / np.linalg.norm(control)
    out = {}
    for arm, U, rows in (
        (DROP, signal, -part),
        (SHAM, sham, -control),
        (MATCH, sham, -ratio * control),
        (FLIP, signal, -2 * part),
        (ONLY, signal, part),
        (FIT, signal, fit(signal)),
        (CONTROL, sham, fit(sham)),
    ):
        delta = rows @ U
        expect = m.predict(x, w) + ((z @ U.T) @ rows.T)
        if arm == ONLY:
            delta -= core
            expect -= z @ core.T
        weights = np.column_stack((core + delta, w[:, -1] - delta @ mu)).astype("<f4")
        received = m.predict(x, weights.astype(float))
        if (
            not np.isfinite(weights).all()
            or np.max(np.abs(received - expect)) > 1e-6
            or np.max(np.abs(received.mean(0) - m.predict(x, w).mean(0))) > 1e-6
        ):
            raise ValueError(
                "Changed mean or mismatch with independent score intervention"
            )
        out[arm] = (weights, float(np.linalg.norm(delta)), float(np.linalg.norm(rows)))
    if abs(out[DROP][1] - out[MATCH][1]) > 1e-8:
        raise ValueError("Control movement mismatch")
    return out


def compute(d):
    x, y, bases = f.training(d)
    return {
        arm: (f.c.prior.pack(d - 1, weights), move, span)
        for arm, (weights, move, span) in edits(
            x, y, f.weights(d, f.POOL), bases[f.SIGNAL], bases[f.SHAM]
        ).items()
    }


@cache
def checked(file=DONE):
    doc = n.STORE.load(file, config())
    for d in a.DEPTHS:
        for arm in ARMS:
            path = head(d, arm)
            sha, move, span = doc[path.name]
            if (
                path.stat().st_size != n.HEAD
                or checksum(path) != sha
                or struct.unpack_from("<i", path.read_bytes())[0] != d - 1
                or not all(math.isfinite(v) and v > 0 for v in (move, span))
            ):
                raise ValueError("Invalid subspace edit")
    return doc


def run():
    if DONE.exists():
        return checked()
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for d in a.DEPTHS:
        action = compute(d)
        if action != compute(d):
            raise ValueError("Unstable weight edits")
        for arm, (raw, move, span) in action.items():
            path = head(d, arm)
            path.write_bytes(raw)
            manifest[path.name] = [checksum(path), move, span]
        print(
            "Verified subspace edits",
            d,
            round(action[MATCH][1] / action[SHAM][1], 3),
            flush=True,
        )
    n.STORE.save(DONE, cfg, manifest, checked)


def job():
    old = m.job()
    return replace(
        old,
        key="portable-exit-surgery",
        marker=DONE,
        command=(*old.command[:-1], SCRIPT.name),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
