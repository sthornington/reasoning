"""Freeze native diagnostic tokens for paired swaps in the last down projection."""

from functools import cache
from pathlib import Path

import dense_reasoning_lattice_trace as trace
import mac_core
from binding_portable import checksum
from width_study import read

b, r = trace.b, trace.r
SCRIPT = Path(__file__)
ROOT = trace.ROOT / "exchange"
DONE = ROOT / "prompts.json"


def cases():
    return [pair for sample in (r.VERIFY, r.REPEAT) for _, pair in r.pairs(sample)]


@cache
def config():
    trace.checked()
    return {
        "driver": checksum(SCRIPT),
        "trace": read(trace.DONE)["digest"],
        "prompts": b.digest(cases()),
    }


def checked(file=None):
    data = b.ref.STORE.load(file or DONE, config())
    if len(data) != 96 or len({tuple(x[0]) for x in data}) != 96:
        raise ValueError("Invalid paired inputs")
    for i, (tokens, label, other) in enumerate(data):
        if (
            not 4 < len(tokens) <= 512
            or tokens[:2] != [1, 17]
            or tokens[-4:] != [34, 35, 6566, 1058]
            or any(
                type(t) is not int or not 0 <= t < 131072
                for t in [*tokens, label, other]
            )
            or label == other
            or data[i ^ 1][1:] != [other, label]
        ):
            raise ValueError("Bad probe token")
    return data


def run():
    from transformers import AutoTokenizer

    cfg = config()
    if DONE.is_file():
        return checked()
    tok = AutoTokenizer.from_pretrained(
        b.infer.path_for(b.SMALL),
        padding_side="left",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    out = []
    for pair in cases():
        for i, ((system, user), answer) in enumerate(pair):
            stem = mac_core.render(system, user)
            text = (
                tok.apply_chat_template(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                + "[THINK][/THINK]Response:"
            )
            if stem != text:
                raise ValueError("Unexpected direct template")
            start = tok.encode(stem, add_special_tokens=False)
            row = [start]
            for choice in (answer, pair[1 - i][1]):
                seq = tok.encode(stem + " " + choice, add_special_tokens=False)
                if seq[:-1] != start:
                    raise ValueError("Not a single token")
                row.append(seq[-1])
            out.append(row)
    ROOT.mkdir(exist_ok=True, parents=True)
    b.ref.STORE.save(DONE, cfg, out, checked)
    return checked()


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        print("Verified native probe inputs", len(run()))
