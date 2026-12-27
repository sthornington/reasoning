"""Vary surface form without changing the training triples, role labels or teacher targets."""

import random
from dataclasses import replace

from operands import panels, questions

PEOPLE = ("Nora", "Robin", "Daniela", "Henry", "Miguel", "Jill", "Simon", "Pat")


def rendered():
    original = questions("fit")
    new = []
    rng = random.Random(398254)
    for i, pair in enumerate(panels()["fit"]):
        early = bool(i & 4)
        order = (1, 0) if i & 8 else (0, 1)
        names = rng.sample(PEOPLE, 2)
        for role in range(3):
            for bit, (total, a, b) in enumerate(pair):
                q = original[6 * i + role * 2 + bit]
                values = (a, b)
                if int(q.answer) != total - (a, b, a + b)[role]:
                    raise ValueError("Operation mismatch")
                if i // 16 == 0:
                    # One quarter remain close to the existing template.
                    start = f"A store has {total} pens."
                    amounts = [
                        f"The {c} order needs {v} pens."
                        for c, v in zip(("red", "blue"), values, strict=True)
                    ]
                    instruction = (
                        "Ship "
                        + ("the red order only", "the blue order only", "both orders")[
                            role
                        ]
                        + "."
                    )
                    ask = "How many pens remain?"
                elif i // 16 == 1:
                    start = f"A bakery has {total} rolls."
                    amounts = [
                        f"{n} orders {v} rolls."
                        for n, v in zip(names, values, strict=True)
                    ]
                    target = (
                        "both orders" if role == 2 else f"only {names[role]}'s order"
                    )
                    instruction = f"The baker fills {target}."
                    ask = "How many rolls are left?"
                elif i // 16 == 2:
                    start = f"A manager has {total} passes to distribute."
                    amounts = [
                        f"{n} requests {v} passes."
                        for n, v in zip(names, values, strict=True)
                    ]
                    target = "both people" if role == 2 else f"{names[role]} alone"
                    instruction = f"The manager gives the requested passes to {target}."
                    ask = "How many passes does the manager keep?"
                else:
                    start = f"A club has {total} credits."
                    amounts = [
                        f"{n} proposes a project costing {v} credits."
                        for n, v in zip(names, values, strict=True)
                    ]
                    target = (
                        "both projects"
                        if role == 2
                        else f"only the project from {names[role]}"
                    )
                    instruction = f"The club funds {target}."
                    ask = "How many credits does the club have left?"
                facts = " ".join(amounts[k] for k in order)
                body = (instruction, facts) if early else (facts, instruction)
                new.append(
                    replace(
                        q,
                        prompt=" ".join([start, *body, ask, "Give only the integer."]),
                    )
                )
    return new
