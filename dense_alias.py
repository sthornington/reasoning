"""A matched replication with symbol and name versions of each counterfactual."""

import itertools
import random
import secrets
from functools import lru_cache
from pathlib import Path

import dense_count_trial as trial
import logic_groups as g
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r, a = trial.r, trial.a
ROOT = trial.c.ROOT / "alias"
SEAL = ROOT / "seal.json"
LABELS = "GHIJKLMNOPQRSTUVWXYZ"
NAMES = ["Ari", "Bella", "Carla", "Damon", "Elliot", "Felix", "Gia", "Harvey", "Iris", "Joel", "Kim", "Lily", "Mabel", "Nolan", "Olive", "Pablo", "Quinn", "Remy", "Sofia", "Troy", "Uma", "Vera", "Walter", "Xena", "Yara", "Zoe", "Anya", "Bruno", "Corin", "Daphne", "Elise", "Finn", "Grace", "Hazel", "Ivan", "Julian", "Kara", "Leo", "Marta", "Nora", "Oscar", "Paula", "Ravi", "Selena", "Tessa", "Victor", "Wendy", "Zara"]
ALIASES = tuple("WXYZ")


def signs(parts):
    names, _, claims = parts
    return tuple(
        (
            tuple(
                names.index(x) for x in claim.split("[")[1].split("]")[0].split(", ")
            ),
            "not one" in claim,
        )
        for claim in claims
    )


def substitute(parts, fresh):
    old, need, claims = parts
    if len(old) != 4 or len(set(fresh)) != 4 or len(fresh) != 4:
        raise ValueError("Not a bijection")
    mapping = dict(zip(old, fresh, strict=True))

    def rename(text):
        prefix, rest = text.split("[")
        words, end = rest.split("]")
        return (
            prefix
            + "["
            + ", ".join(mapping[item] for item in words.split(", "))
            + "]"
            + end
        )

    return tuple(fresh), need, tuple(map(rename, claims))


@lru_cache(maxsize=1)
def catalog():
    prior = list(r.inputs()) + [a.parse(q.prompt) for q in a.t.rows(a.t.TRAIN)]
    used = {g.signature(signs(parts)) for parts in prior}
    choices = {pair: {} for pair in g.COUNTS}
    groups = [s for k in (1, 2) for s in itertools.combinations(range(4), k)]
    for fixed in itertools.combinations(groups, 3):
        for extra in ((), (2,), (3,)):
            if {(0, *extra), (1, *extra)} & set(fixed):
                continue
            for flags in itertools.product((False, True), repeat=4):
                rule = (tuple(zip(fixed, flags[:3], strict=True)), extra, flags[3])
                forms = [g.change(rule, i) for i in (0, 1)]
                u, v = map(g.counts, forms)
                for flip, stable in g.COUNTS:
                    if (
                        all(z.count(n) == 1 for z in (u, v) for n in (flip, stable))
                        and {u.index(flip), v.index(flip)} == {0, 1}
                        and u.index(stable) == v.index(stable) >= 2
                    ):
                        sigs = tuple(sorted(map(g.signature, forms)))
                        if set(sigs).isdisjoint(used):
                            choices[(flip, stable)].setdefault(sigs, rule)
    return choices


def render(parts, mode):
    names, need, claims = parts
    return (
        f"One of {', '.join(names)} holds a key. The number of true statements must be {need}. "
        + " ".join(claims)
        + f" Who holds it? Give only the {mode}."
    )


def options(seed):
    rng = random.Random(seed)
    pool = {}
    for needs, choices in catalog().items():
        for (u, v), rule in choices.items():
            if u == v:
                pool.setdefault(u, []).append((needs, rule))
    if len(pool) != 17:
        raise ValueError("Changed unseen structural set")
    all_groups = []
    for sig in rng.sample(sorted(pool), len(pool)):
        needs, rule = rng.choice(pool[sig])
        candidates = tuple(rng.sample(LABELS, 4))
        names = tuple(rng.sample(NAMES, 4))
        order = tuple(rng.sample(candidates, 4))
        positions = rng.sample(range(4), 4)
        reverse = [rng.randrange(2) for _ in positions]
        sides = rng.sample((0, 1), 2)
        group = []
        for need in needs:
            for side in sides:
                layout = g.change(rule, side)
                ys = g.counts(layout)
                if ys.count(need) != 1:
                    raise ValueError("Ambiguous")
                winner = order.index(candidates[ys.index(need)])
                claims = []
                for pos, back in zip(positions, reverse, strict=True):
                    ids, neg = layout[pos]
                    labels = [candidates[i] for i in ids]
                    if back:
                        labels.reverse()
                    claims.append(
                        f"The holder is {'not ' if neg else ''}one of [{', '.join(labels)}]."
                    )
                part = (order, need, tuple(claims))
                group.append((part, substitute(part, names), winner))
        if len({row[2] for row in group[:3]}) != 3 or group[2][2] != group[3][2]:
            raise ValueError("Invalid intervention")
        for part, other, w in group:
            if (
                g.signature(signs(part)) != sig
                or signs(other) != signs(part)
                or substitute(other, part[0]) != part
                or g.counts(signs(part)).index(part[1]) != w
            ):
                raise ValueError("Changed structure")
        all_groups.append(group)
    return all_groups


def panel(seed):
    rows = []
    for i, group in enumerate(options(seed)):
        for j, (part, other, winner) in enumerate(group):
            for idx, (p, mode) in enumerate(((part, "letter"), (other, "name"))):
                text = render(p, mode)
                if a.parse(text) != p:
                    raise ValueError("Changed prompt")
                rows.append((f"p{i}-{j}-{idx}", text, p[0][winner]))
    old = set(a.train()[1])
    if len({s for _, s, _ in rows}) != 136 or old.intersection(
        p for _, text, _ in rows for p in a.prompts(a.parse(text))
    ):
        raise ValueError("Contaminated prompt")
    return rows


def register(seed):
    data = panel(seed)
    return {
        "version": 1,
        "seed": seed,
        "examples": digest(data),
        "teacher": read(r.h.SEAL)["registration"]["weights"][r.h.TEACHER],
        "corrections": read(trial.fit.DONE)["digest"],
        "source": checksum(Path(__file__)),
        "student": a.d.packed()["model"],
        "system": a.t.g.DIRECT,
        "alias": list(ALIASES),
    }


def checked(file=SEAL):
    doc = read(file)
    cfg = doc["registration"]
    if doc["digest"] != digest(cfg) or cfg != register(cfg["seed"]):
        raise ValueError("Changed independent panel")
    return panel(cfg["seed"])


def prepare():
    if SEAL.exists():
        checked()
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = register(secrets.randbits(50))
    pending = SEAL.with_suffix(".pending")
    write(pending, {"registration": cfg, "digest": digest(cfg)})
    checked(pending)
    pending.replace(SEAL)
    print("Sealed", 136, "questions in 17 held structures")


def job():
    from campaign import Work

    return Work(
        "alias-seal",
        SEAL,
        (*a.d.job().command[:-2], "dense_alias.py"),
        (trial.fit.DONE, r.marker(r.RESET), r.h.SEAL),
    )


if __name__ == "__main__":
    prepare()
