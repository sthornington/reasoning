"""Fresh factorial decisions for tracing changes between two dense widths."""

import random
import secrets
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import dense_narrow_logic as narrow
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = narrow.ROOT / "cross"
SEAL = ROOT / "panels.json"
SYSTEM = "Use the information provided. Reply with only YES or NO."
DOMAINS = ("balance", "logic", "evidence", "lookup")
FIT, CHECK, TEST = SPLITS = ("fit", "check", "test")
COUNTS = {FIT: 8, CHECK: 8, TEST: 12}
NAMES = (
    "Ash",
    "Bay",
    "Cedar",
    "Dune",
    "Elm",
    "Fir",
    "Glen",
    "Heath",
    "Ivy",
    "Juniper",
    "Lake",
    "Moor",
    "Oak",
    "Pine",
    "Ridge",
    "Willow",
    "Birch",
    "Brook",
    "Cliff",
    "Dawn",
    "East",
    "Fern",
    "Grove",
    "Hill",
    "Isle",
    "Jet",
    "Knoll",
    "Loft",
    "Marsh",
    "Nest",
    "Olive",
    "Park",
    "Reef",
    "Spring",
    "Tide",
    "Vale",
    "West",
    "Yew",
    "Rock",
    "Peak",
)


@dataclass(frozen=True)
class Item:
    domain: str
    prompt: str
    yes: bool


def group(domain, split, rng, serial):
    names = rng.sample(NAMES, 4)
    site, other, first, second = names
    cutoff = rng.randint(24, 76)
    left, right = rng.randint(1, 7), rng.randint(1, 7)
    start = cutoff + rng.randint(11, 22)
    label = f"{rng.choice('BDFGHJLMNPRSTV')}{serial:04d}"
    if split == FIT:
        prefix = f"Case {label}. "
    elif split == CHECK:
        prefix = f"File {label}. "
    else:
        prefix = f"Record {label}. "
    below, above = cutoff - left, cutoff + right
    flip = rng.randrange(4)
    out = []
    for j in range(4):
        u, v = (j ^ flip) & 1, (j ^ flip) // 2
        value = (below, above)[u]
        if domain == "balance":
            goal = ("more", "fewer")[v]
            removed = start - value
            text = {
                FIT: f"A tray held {start} counters. We took out {removed}. Are there {goal} than {cutoff} counters left?",
                CHECK: f"Of {start} available seats, {removed} were booked. Are {goal} than {cutoff} seats still available?",
                TEST: f"The warehouse started with {start} crates and shipped {removed}. Does it now have {goal} than {cutoff} crates?",
            }[split]
            yes = (start - removed > cutoff) if v == 0 else (start - removed < cutoff)
        elif domain == "logic":
            given = (site, other)[u]
            goal = (first, second)[v]
            text = {
                FIT: f"The route from {site} ends at {first}. The route from {other} ends at {second}. A parcel starts at {given}. Does its route end at {goal}?",
                CHECK: f"The {site} switch lights {first} alone. The {other} switch lights {second} alone. Only {given} was pressed. Is {goal} lit?",
                TEST: f"Exactly two lockers are in use. {site} has the key to {first} and {other} has the key to {second}. Each key opens only its own locker. Can {given} open {goal}?",
            }[split]
            yes = {site: first, other: second}[given] == goal
        elif domain == "evidence":
            # Both readings are present. Only the specified site may affect the decision.
            goal = (site, other)[v]
            measures = {site: value, other: (above, below)[u]}
            text = {
                FIT: f"The measured rates are {site} {measures[site]} and {other} {measures[other]}. The minimum is {cutoff}. Does {goal} meet the minimum?",
                CHECK: f"Test results in points: {site} {measures[site]}, {other} {measures[other]}. A score of {cutoff} or higher passes. Did {goal} pass?",
                TEST: f"An audit requires at least {cutoff} units. It recorded {measures[site]} at {site} and {measures[other]} at {other}. Is {goal} compliant?",
            }[split]
            yes = measures[goal] >= cutoff
        elif domain == "lookup":
            have = (site, other)[u]
            need = (site, other)[v]
            text = {
                FIT: f"One archive entry is required, the one for {need}. You have read only the complete entry for {have}. Do you need another lookup?",
                CHECK: f"The only evidence on hand is the full {have} report. You must cite the {need} report and nothing else. Is another search necessary?",
                TEST: f"You have the full invoice for {have} and no others. Your sole task is to verify the invoice for {need}. Must you fetch a document?",
            }[split]
            yes = have != need
        else:
            raise ValueError("Unsupported domain")
        out.append(Item(domain, prefix + text, yes))
    if [x.yes for x in out] != [out[0].yes, not out[0].yes, not out[0].yes, out[0].yes]:
        raise ValueError("Missing crossover")
    return out


@lru_cache(maxsize=2)
def panels(seed):
    rng = random.Random(seed)
    serials = iter(rng.sample(range(1000, 9999), sum(COUNTS.values()) * len(DOMAINS)))
    sets = {}
    used = set()
    for split in SPLITS:
        rows = []
        for _ in range(COUNTS[split]):
            for domain in DOMAINS:
                serial = next(serials)
                for _ in range(100):
                    part = group(domain, split, rng, serial)
                    texts = {v.prompt.split(". ", 1)[1] for v in part}
                    if len(texts) == 4 and used.isdisjoint(texts):
                        break
                else:
                    raise ValueError("Could not isolate the prompts")
                used.update(texts)
                rows.extend(part)
        sets[split] = tuple(rows)
    return sets


def registration(seed):
    return {
        "source": checksum(Path(__file__)),
        "seed": seed,
        "system": SYSTEM,
        "splits": {k: digest(list(map(asdict, qs))) for k, qs in panels(seed).items()},
        "wide": narrow.a.config()["model"],
        "compact": narrow.config()["model"],
    }


def items(split, file=SEAL):
    doc = read(file)
    if registration(doc["seed"]) != doc:
        raise ValueError("Invalid panel registration")
    return panels(doc["seed"])[split]


def seal():
    if not SEAL.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        tmp = SEAL.with_suffix(".pending")
        write(tmp, registration(secrets.randbits(62)))
        items(FIT, tmp)
        tmp.replace(SEAL)
    print("Verified sealed panels", *[len(items(s)) for s in SPLITS], flush=True)


if __name__ == "__main__":
    seal()
