"""CPU audit of real value and output tensors using synthetic attention coefficients, without loading a model."""

import json
from types import SimpleNamespace

from activation_map import OUT, TARGET
from basis_trial import change_basis, rotations
from inquiry import write
from skills_probe import LAB


def verify():
    import torch
    from safetensors import safe_open

    lock = json.loads((OUT / "heads.json").read_text())
    layer = int(lock["key"].split(".")[0])
    head = lock["selection"]["peak"]
    path = LAB / TARGET / "model"
    cfg = json.loads((path / "config.json").read_text())
    nq, nv, w = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as f:

        def weights(k):
            return f.get_tensor(
                f"model.layers.{layer}.self_attn.{k}_proj.weight"
            ).float()

        att = SimpleNamespace(
            v_proj=SimpleNamespace(weight=weights("v"), bias=None),
            o_proj=SimpleNamespace(weight=weights("o")),
        )
    torch.manual_seed(94688)
    tokens = torch.randn(23, cfg["hidden_size"], dtype=torch.float64)
    mix = torch.randn(nq, 23, 23, dtype=torch.float64).tril().softmax(-1)

    def output():
        values = tokens @ att.v_proj.weight.double().T
        values = (
            values.reshape(23, nv, w).repeat_interleave(nq // nv, dim=1).transpose(0, 1)
        )
        hidden = (mix @ values).transpose(0, 1).flatten(1)
        return hidden @ att.o_proj.weight.double().T

    ref = output()
    results = {}
    for name, (r, col) in rotations(torch.randn(89, w)).items():
        error = (
            (r.double().T @ r.double() - torch.eye(w, dtype=torch.float64))
            .abs()
            .max()
            .item()
        )
        with change_basis(att, head, nq, nv, r):
            drift = (output() - ref).norm() / ref.norm()
            assert drift < 1e-6 and error < 1e-6
        assert torch.equal(ref, output())
        results[name] = {"orthogonality_error": error, "relative_error": float(drift)}
    return results


if __name__ == "__main__":
    data = verify()
    print(data)
    write(OUT / "cpu-check.json", data)
