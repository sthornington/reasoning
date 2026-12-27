"""Live answer scheduling for a deliberating Ministral GGUF. No reference or scoring access."""

from dataclasses import dataclass

from reserved_replay import CAP, END, LIMIT, split

BUDGET = CAP + len(END) + LIMIT


@dataclass(frozen=True)
class Reply:
    text: str
    tokens: int
    done: bool
    state: str


def generate(engine, direct, prompts):
    """Accept native token lists through the open work marker. Return only final answers."""
    if not prompts or any(ids[-1:] != [34] for ids in prompts):
        raise ValueError("Expected an open work field")
    results = [None] * len(prompts)
    ordinary = []
    forced = []
    first = engine.complete(prompts, CAP)
    for i, r in enumerate(first):
        text, _, finished = engine.decode(r, CAP)
        state, prefix = split(r["tokens"])
        if state != "closed":
            forced.append((i, prompts[i] + prefix + END, state))
        elif finished:
            results[i] = Reply(text, len(r["tokens"]), True, state)
        else:
            ordinary.append((i, prompts[i] + r["tokens"]))

    if ordinary:
        raw = engine.complete([x for _, x in ordinary], BUDGET - CAP)
        for (i, _), r in zip(ordinary, raw, strict=True):
            engine.decode(r, BUDGET - CAP)
            tokens = first[i]["tokens"] + r["tokens"]
            full = {**r, "tokens": tokens, "tokens_predicted": len(tokens)}
            text, _, done = engine.decode(full, BUDGET)
            results[i] = Reply(text, len(tokens), done, "closed")
    if forced:
        raw = direct.complete([x for _, x, _ in forced], LIMIT)
        for (i, _, state), r in zip(forced, raw, strict=True):
            text, _, done = direct.decode(r, LIMIT)
            used = len(first[i]["tokens"]) + len(END) + len(r["tokens"])
            results[i] = Reply(text, used, done, state)
    if any(v is None or not 1 <= v.tokens <= BUDGET for v in results):
        raise RuntimeError("Incomplete or over-budget answer")
    return results
