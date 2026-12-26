"""Check Theta's published layer descriptor coverage for Ministral FFN tensors."""

import hashlib
import json
import subprocess
from pathlib import Path

from download import CURL, DEFAULT_ROOT, MODELS

INDEX = Path(".local/theta-source/lape_index.json")
REV = "f7e7f518f777035b8cb0dedf835603145c3caedf"
SHA = "b654ac413a57ae8324119bc1677ed066efb83c6dc8bc9f43325d25a91784d535"


def main():
    if not INDEX.exists():
        INDEX.parent.mkdir(exist_ok=True, parents=True)
        url = f"https://huggingface.co/weightspacelabs/theta-200M/resolve/{REV}/preprocessing/lape_index.json"
        subprocess.run(CURL + ["-o", str(INDEX), url], check=True)
    data = INDEX.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected Theta descriptor index")
    known = set(json.loads(data))
    print(len(known), "unique descriptors")
    for role in ("student", "middle", "dense"):
        repo, rev = MODELS[role]
        path = DEFAULT_ROOT / repo.split("/")[-1] / rev
        cfg = json.loads((path / "config.json").read_text())["text_config"]
        index = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        width, hidden = cfg["intermediate_size"], cfg["hidden_size"]
        names = [
            key
            for key in index
            if ".mlp." in key and key.startswith("language_model.model.layers.")
        ]
        assert len(names) == 3 * cfg["num_hidden_layers"]
        print(role, len(names), "FFN tensors")
        for prefix in ("language_model.model.", "model.language_model.", "model.", ""):
            matches = 0
            for name in names:
                shape = (
                    (hidden, width)
                    if name.endswith("down_proj.weight")
                    else (width, hidden)
                )
                key = prefix + name.removeprefix("language_model.model.")
                matches += f"name: {key}, shape: {shape}" in known
            print(prefix + "layers.", matches)


if __name__ == "__main__":
    main()
