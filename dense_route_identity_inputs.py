"""Freeze same-length token pairs for the repeated-card counterfactual."""

from pathlib import Path

import dense_context_cross as x
import dense_route_identity as a
from binding_portable import checksum
from skills_probe import digest

ROOT = a.ROOT / "exchange"
READY = ROOT / "matched.json"
ARMS = ("target0", "other0")
SCRIPT = Path(__file__)


def inputs():
    return [(ps[k], a.e.target(q, cat)) for _, q, cat, ps in a.cases()[1] for k in ARMS]


def config():
    return {
        "driver": checksum(SCRIPT),
        "synthetic": checksum(a.SCRIPT),
        "prompts": digest(inputs()),
        "encoding": checksum(Path(x.e.base.transfer.__file__)),
    }


def validate(data):
    if len(data) != 96 or len({tuple(seq) for seq in data}) != 96:
        raise ValueError("Wrong pair count")
    for i in range(0, len(data), 2):
        left, right = data[i : i + 2]
        if len(left) != len(right) or not 16 < len(left) <= 512:
            raise ValueError("Unmatched lengths")
        for seq in (left, right):
            if (
                seq[:2] != [1, 17]
                or seq[-4:] != [34, 35, 6566, 1058]
                or not all(type(k) is int and 0 <= k < 131072 for k in seq)
            ):
                raise ValueError("Wrong prompt template")
        idx = [i for i, (x, y) in enumerate(zip(left, right, strict=True)) if x != y]
        if not 0 < idx[0] < idx[-1] < len(left) - 5:
            raise ValueError("Unidentified card")
    return data


def checked(file=READY):
    return validate(a.j.c.load(file, config()))


def run():
    if READY.is_file():
        return checked()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        x.e.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    sequences = []
    for (system, q), gold in inputs():
        ids, answer = x.e.base.transfer.encode(
            tok, {"system": system, "user": q, "gold": gold}
        )
        if answer != [x.gain.tab.ACTIONS[gold], tok.eos_token_id]:
            raise ValueError("Different vocabulary")
        sequences.append(ids)
    ROOT.mkdir(parents=True, exist_ok=True)
    a.j.c.save(READY, config(), validate(sequences), checked)
    print("Verified", len(sequences) // 2, "token pairs", flush=True)


if __name__ == "__main__":
    run()
