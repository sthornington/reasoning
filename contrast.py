"""Counterfactual training pairs. The entity link changes, while the number stays fixed."""

import random

from core_eval import SYSTEM, name


def paired_examples(count=384):
    rng = random.Random(71133)
    used = set()
    for i in range(count):
        item, key, other, decoy = [name(rng, used) for _ in range(4)]
        value, foil = rng.sample(range(11, 995), 2)
        start, record, question = [
            (
                f"The {item} concert took place at {key} Arena.",
                "The capacity of {} Arena is {}.",
                f"How many people fit in the arena that hosted the {item} concert?",
            ),
            (
                f"{key} wrote the poem {item}.",
                "{} won a prize in {}.",
                f"In what year did the writer of {item} win a prize?",
            ),
            (
                f"The {item} parcel was sent to the {key} branch.",
                "The {0} branch has code {1}.",
                f"What is the code of the branch receiving the {item} parcel?",
            ),
            (
                f"Flight {item} landed in {key}.",
                "The airport in {} has {} gates.",
                f"How many gates are at the airport where flight {item} landed?",
            ),
            (
                f"The airline {item} is owned by {key}.",
                "{} owns {} aircraft.",
                f"How many aircraft belong to the owner of {item}?",
            ),
            (
                f"The {item} meeting is in the {key} building.",
                "The {0} building has {1} floors.",
                f"How many floors are in the building hosting the {item} meeting?",
            ),
        ][i % 6]
        extra = [record.format(decoy, foil)] if rng.getrandbits(1) else []
        order = list(range(2 + len(extra)))
        rng.shuffle(order)
        for supplied in [True, False]:
            docs = [start, record.format(key if supplied else other, value), *extra]
            prompt = (
                " ".join(docs[j] for j in order)
                + "\n"
                + question
                + " Give the number or UNKNOWN."
            )
            yield {
                "uid": f"link-{i}-{int(supplied)}",
                "kind": "contrast",
                "user": prompt,
                "system": SYSTEM,
                "gold": str(value) if supplied else "UNKNOWN",
            }
