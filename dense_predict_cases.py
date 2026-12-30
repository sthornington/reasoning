"""Independent phrasings for the frozen single-prompt prediction study."""

import random
from dataclasses import asdict
from pathlib import Path

import dense_predict_fit as fit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, c = fit.t, fit.t.c
ROOT = fit.ROOT / "challenge"
SEED = 375091
A, B = NEW = ("first", "second")
SEAL = ROOT / "sealed.json"


def group(domain, style, rng, number):
    i = NEW.index(style)
    a, b, x, y = rng.sample(c.NAMES, 4)
    cut = rng.randint(23, 74)
    low, high = cut - rng.randint(1, 8), cut + rng.randint(1, 8)
    start = cut + rng.randint(11, 23)
    orient = rng.randrange(4)
    rows = []
    for j in range(4):
        u, v = (j ^ orient) % 2, (j ^ orient) // 2
        m, n = (low, high)[u], (high, low)[u]
        src, dest, name = (a, b)[u], (x, y)[v], (a, b)[v]
        if domain == "balance":
            text = (
                f"After a withdrawal of {start - m} coins from a purse of {start} coins, is the balance {('above', 'below')[v]} {cut} coins?",
                f"Are {('more', 'fewer')[v]} than {cut} lamps still working if {start - m} of the original {start} lamps broke and the rest still work?",
            )[i]
            yes = (m > cut) if v == 0 else (m < cut)
        elif domain == "logic":
            text = (
                f"Is {dest} assigned to {src}? The entire assignment list pairs {a} with {x} and {b} with {y}.",
                f"The {x} label is on box {a} alone. The {y} label is on box {b} alone. Does box {src} bear the {dest} label?",
            )[i]
            yes = {a: x, b: y}[src] == dest
        elif domain == "evidence":
            text = (
                f"Should {name} be admitted? Admission requires a mark of {cut} or more. The marks are {m} for {a} and {n} for {b}.",
                f"At {a} we counted {m} trees. At {b} we counted {n}. To earn a grant a site needs at least {cut} trees. Does {name} earn a grant?",
            )[i]
            yes = {a: m, b: n}[name] >= cut
        elif domain == "lookup":
            text = (
                f"You hold only the full transcript of {src}. Is a further lookup needed to read the complete transcript of {name} and no other transcript?",
                f"Must you obtain another file? You need only the full file for {name}. You already have the entire file for {src} and nothing else.",
            )[i]
            yes = name != src
        else:
            raise ValueError("Unknown task")
        rows.append(c.Item(domain, f"Trial {number}. " + text, yes))
    return rows


def generate(exclude):
    rng = random.Random(SEED)
    ids = iter(rng.sample(range(1000, 10000), 64))
    seen = {q.prompt.split(". ", 1)[1] for q in exclude}
    out = {}
    for name in NEW:
        items = []
        for _ in range(8):
            for domain in c.DOMAINS:
                number = next(ids)
                for _ in range(100):
                    block = group(domain, name, rng, number)
                    texts = {q.prompt.split(". ", 1)[1] for q in block}
                    if len(texts) == 4 and not seen.intersection(texts):
                        break
                else:
                    raise ValueError("Repeated content")
                seen.update(texts)
                a, b, x, y = (q.yes for q in block)
                if a == b or (a, b) != (y, x):
                    raise ValueError("Invalid group")
                items.extend(block)
        out[name] = items
    return out


def cases():
    prior = list(fit.p.t.items())
    for panels in (fit.p.items(), t.panels()):
        prior.extend(q for full in panels.values() for q in full)
    return generate(prior)


def config():
    return {
        "source": checksum(Path(__file__)),
        "fit": read(fit.DONE)["digest"],
        "winner": fit.m.checked()["winner"],
        "prompts": {k: digest([asdict(q) for q in v]) for k, v in cases().items()},
        "system": c.SYSTEM,
        "seed": SEED,
    }


def checked(file=SEAL):
    cfg = config()
    if read(file) != cfg:
        raise ValueError("Changed replication inputs")
    return cfg


def run():
    if SEAL.exists():
        return checked()
    from inquiry import write

    ROOT.mkdir(parents=True, exist_ok=True)
    fit.checked()
    tmp = SEAL.with_suffix(".pending")
    write(tmp, config())
    checked(tmp)
    tmp.replace(SEAL)
    print("Frozen prediction study", len(NEW), fit.p.N, flush=True)


def job():
    from campaign import Work

    return Work(
        "predict-seal", SEAL, ("python3", "dense_predict_cases.py"), (fit.DONE,)
    )


if __name__ == "__main__":
    run()
