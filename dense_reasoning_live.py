"""Recompute the 744 + 24 policy on the live student, including autonomous interactions."""

import sys
from functools import cache
from pathlib import Path

import dense_reasoning_reserve as v
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

n, b, q = v.n, v.b, v.q
MODE = b.LONG
ROLE = b.SMALL
ROOT = n.ROOT / "live"
SCRIPT = Path(__file__)
DONE = ROOT / "verified.json"


class Reserve:
    def __init__(self, model, guide):
        self.model = model
        self.guide = guide
        self.thinking = True

    def generate(self, prompts, budget):
        if not self.thinking or budget != v.TOTAL:
            raise ValueError("Changed deadline")
        self.model.thinking = True
        self.model.guidance = self.guide
        long = self.model.generate(prompts, v.DEADLINE)
        if len(long) != len(prompts):
            raise ValueError("Missing long response")
        need = []
        result = []
        for i, (text, size, stop) in enumerate(long):
            count = size + int(stop)
            if not 1 <= count <= v.DEADLINE or (not stop and count != v.DEADLINE):
                raise ValueError("Invalid first pass")
            if not (stop and text.strip()):
                need.append(i)
            result.append((text, count, stop))
        if need:
            self.model.thinking = False
            self.model.guidance = ""
            short = self.model.generate([prompts[i] for i in need], v.RESERVE)
            for i, (text, size, stop) in zip(need, short, strict=True):
                count = size + int(stop)
                if not 1 <= count <= v.RESERVE or (not stop and count != v.RESERVE):
                    raise ValueError("Invalid backup pass")
                result[i] = text, result[i][1] + count, stop
        return result


@cache
def config():
    return {
        "driver": checksum(SCRIPT),
        "policy": checksum(Path(v.__file__)),
        "source": b.config(ROLE, b.FORMS[0], b.DIRECT),
        "native": n.native(ROLE).config(ROLE, b.FORMS[0], MODE),
        "direct": read(b.receipt(ROLE, b.DIRECT))["digest"],
        "long": read(n.native(ROLE).receipt(ROLE, MODE))["digest"],
        "split": [v.DEADLINE, v.RESERVE],
        "batch": n.BATCH,
    }


@cache
def trial(form):
    if form not in b.FORMS:
        raise ValueError("Unknown form")
    m = isolated(b.ref)
    m.ROOT = ROOT / form
    m.panel = b.stage(ROLE, form).panel
    m.BATCH = n.BATCH
    m.config = lambda mode: {
        **config(),
        "form": form,
        "mode": mode,
        "inputs": b.digest(m.panel.panel()),
    }
    return m


def comparison():
    results = {}
    for s in b.FORMS:
        a = v.opened(b.stage(ROLE, s), b.DIRECT)
        c = v.opened(n.native(ROLE).stage(ROLE, s), MODE)
        live = v.opened(trial(s), MODE)
        if len(live) != 288 or live.keys() != a.keys() or live.keys() != c.keys():
            raise ValueError("Different openings")
        mismatch = 0
        for key, reply in live.items():
            expected, _, count = v.decide(a[key], c[key])
            mismatch += int((expected[0], count, expected[2]) != tuple(reply))
        results[s] = [mismatch, read(trial(s).marker(MODE))["digest"]]
    return results


def verified(file=None):
    data = b.ref.STORE.load(file or DONE, config())
    if data != comparison():
        raise ValueError("Changed replay agreement")
    return data


def run():
    import torch

    from rule_cross import signature

    if DONE.exists():
        return verified()
    torch.set_num_threads(3)
    b.verified(ROLE, b.DIRECT)
    n.native(ROLE).verified(ROLE, MODE)
    if signature(ROLE) != b.SOURCES[ROLE]:
        raise ValueError("Changed model")
    engine = Reserve(b.infer.Student(role=ROLE, direct=True), n.guide(ROLE))
    for s in b.FORMS:
        m = trial(s)
        m.ROOT.mkdir(exist_ok=True, parents=True)
        m.run(MODE, engine)
        m.checked(MODE)
        print("Verified live reserve", s, flush=True)
    b.ref.STORE.save(DONE, config(), comparison(), verified)
    verified()


def job():
    from campaign import Work

    return Work(
        "reasoning-live-reserve",
        DONE,
        ("./torch-run", SCRIPT.name),
        (n.job(ROLE).marker, b.receipt(ROLE, b.DIRECT)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:]:
            raise ValueError("Unexpected arguments")
        run()
