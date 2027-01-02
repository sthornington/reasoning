"""Keep the generated context and force only an unfinished thinking section to close."""

import sys
from functools import cache
from pathlib import Path

import dense_reasoning_live as live
from binding_portable import checksum
from dense_action_parent import isolated

v, b = live.v, live.b
SCRIPT = Path(__file__)
CLOSE = 35
ROOT = live.ROOT.parent / "close"
DONE = ROOT / "verified.json"


class CloseAtLimit:
    def __init__(self, prefix, eos):
        self.prefix = prefix
        self.eos = eos
        self.seen = False

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.prefix :]
        # The closer uses token 744, leaving 24 more tokens including EOS.
        if generated.shape[1] != v.DEADLINE - 1:
            return scores
        self.seen = True
        active = ~((generated == CLOSE) | (generated == self.eos)).any(1)
        out = scores.clone()
        out[active] = -float("inf")
        out[active, CLOSE] = 0
        return out


class Generator:
    def __init__(self, model, eos):
        self.model, self.eos = model, eos

    def generate(self, **kwargs):
        if kwargs["max_new_tokens"] != v.TOTAL or "logits_processor" in kwargs:
            raise ValueError("Unexpected generation control")
        start = kwargs["input_ids"].shape[1]
        control = CloseAtLimit(start, self.eos)
        outputs = self.model.generate(**kwargs, logits_processor=[control])
        if outputs.shape[1] - start >= v.DEADLINE and not control.seen:
            raise ValueError("Missing deadline control")
        return outputs


def engine(source, guide):
    if (
        source.tok.encode("[/THINK]", add_special_tokens=False) != [CLOSE]
        or source.tok.eos_token_id != 2
    ):
        raise ValueError("Wrong format tokens")
    wrapper = b.Engine(source)
    source.guidance = guide
    source.model = Generator(source.model, source.tok.eos_token_id)
    return wrapper


@cache
def driver():
    m = isolated(live)
    m.ROOT, m.DONE, m.Reserve = ROOT, DONE, engine
    cfg = m.config
    m.config = lambda: {
        **cfg(),
        "closer": CLOSE,
        "policy_script": checksum(SCRIPT),
        "cut": v.DEADLINE,
    }
    return m


def job():
    from campaign import Work

    return Work(
        "reasoning-live-close", DONE, ("./torch-run", SCRIPT.name), live.job().requires
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:]:
            raise ValueError("Unexpected arguments")
        driver().run()
