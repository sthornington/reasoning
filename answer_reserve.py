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


def generate(engine, direct, prompts, *, traces=None, cap=CAP):
    """Return final answers. An optional private buffer receives completion token IDs."""
    if not prompts or any(ids[-1:] != [34] for ids in prompts):
        raise ValueError("Expected an open work field")
    if type(cap) is not int or not 1 <= cap <= CAP:
        raise ValueError("Invalid work allowance")
    budget = cap + len(END) + LIMIT
    results = [None] * len(prompts)
    paths = [None] * len(prompts)
    ordinary = []
    forced = []
    first = engine.complete(prompts, cap)
    for i, r in enumerate(first):
        text, _, finished = engine.decode(r, cap)
        state, prefix = split(r["tokens"], cap)
        if state != "closed":
            forced.append((i, prompts[i] + prefix + END, state))
        elif finished:
            paths[i] = r["tokens"]
            results[i] = Reply(text, len(r["tokens"]), True, state)
        else:
            ordinary.append((i, prompts[i] + r["tokens"]))

    if ordinary:
        raw = engine.complete([x for _, x in ordinary], budget - cap)
        for (i, _), r in zip(ordinary, raw, strict=True):
            engine.decode(r, budget - cap)
            tokens = first[i]["tokens"] + r["tokens"]
            full = {**r, "tokens": tokens, "tokens_predicted": len(tokens)}
            text, _, done = engine.decode(full, budget)
            paths[i] = tokens
            results[i] = Reply(text, len(tokens), done, "closed")
    if forced:
        raw = direct.complete([x for _, x, _ in forced], LIMIT)
        for (i, prior, state), r in zip(forced, raw, strict=True):
            paths[i] = prior[len(prompts[i]) :] + r["tokens"]
            text, _, done = direct.decode(r, LIMIT)
            used = len(first[i]["tokens"]) + len(END) + len(r["tokens"])
            results[i] = Reply(text, used, done, state)
    if any(v is None or not 1 <= v.tokens <= budget for v in results):
        raise RuntimeError("Incomplete or over-budget answer")
    if traces is not None:
        traces.extend(paths)
    return results
