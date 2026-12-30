"""Locate the exact last token in each Nemotron prefill before changing residuals."""

from functools import partial

LAYERS = (21, 43, 65, 87)
D = 4096


def positions(prompts, flat):
    """Do not depend on scheduler order or on one sequence per forward."""
    known = {tuple(row): i for i, row in enumerate(prompts)}
    if not known or () in known or len(known) != len(prompts):
        raise ValueError("Expected distinct teacher requests")
    lengths = sorted({len(seq) for seq in known})
    scan = 0
    result = []
    while scan < len(flat):
        matches = [
            (known[tuple(flat[scan : scan + n])], scan + n - 1)
            for n in lengths
            if scan + n <= len(flat) and tuple(flat[scan : scan + n]) in known
        ]
        if not matches and result and not any(flat[scan:]):
            break
        if len(matches) != 1:
            raise ValueError("Expected intact prefills without prefix caching")
        result.append(matches[0])
        scan = result[-1][1] + 1
    if not result or len({a for a, _ in result}) != len(result):
        raise ValueError("Repeated or empty prefill")
    return result


class Tape:
    def __init__(self, model, prompts, site, delta):
        import torch

        if len(model.layers) != 88 or not 1 <= len(prompts) <= 16:
            raise ValueError("Expected single-worker Nemotron Super")
        self.prompts = prompts
        self.site = site
        self.delta = None
        if site != -1:
            if site not in LAYERS or len(delta) != len(prompts) * D * 4:
                raise ValueError("Invalid residual patch")
            self.delta = torch.frombuffer(
                bytearray(delta), dtype=torch.float32
            ).reshape(len(prompts), D)
            if not self.delta.isfinite().all():
                raise ValueError("Invalid intervention")
        elif delta:
            raise ValueError("Unexpected residual patch")
        self.observed = [model.embed_tokens, *(model.layers[i] for i in LAYERS)]
        self.original_hooks = self.registry()
        self.handles = []
        self.seen = set()
        self.indices = []
        self.values = {}
        self.handles.append(model.embed_tokens.register_forward_pre_hook(self.start))
        for l in LAYERS if self.delta is None else (site,):
            self.handles.append(
                model.layers[l].register_forward_hook(partial(self.after, l))
            )

    def registry(self):
        return [
            (
                tuple(module._forward_hooks.items()),
                tuple(module._forward_pre_hooks.items()),
            )
            for module in self.observed
        ]

    def start(self, module, args):
        tokens = args[0]
        if tokens.ndim != 1:
            raise ValueError("Expected one flat input")
        self.indices = positions(self.prompts, tokens.tolist())
        self.n = len(tokens)

    def after(self, site, module, args, outputs):

        branch, residual = outputs
        if (
            not self.indices
            or branch.shape != (self.n, D)
            or branch.shape != residual.shape
        ):
            raise ValueError("Changed residual layout")
        ids, ix = map(list, zip(*self.indices, strict=True))
        for idx in ids:
            if (site, idx) in self.seen:
                raise ValueError("Duplicate measurement")
            self.seen.add((site, idx))
        if self.delta is None:
            selected = branch[ix].float() + residual[ix].float()
            self.values[site, tuple(ids)] = selected.detach()
            return None
        result = branch.clone()
        result[ix] = (branch[ix].float() + self.delta[ids].to(branch.device)).to(
            branch.dtype
        )
        return result, residual

    def close(self):
        import torch

        for h in self.handles:
            h.remove()
        if self.registry() != self.original_hooks:
            raise ValueError("Incomplete hook restoration")
        sites = LAYERS if self.delta is None else (self.site,)
        if self.seen != {(site, i) for i in range(len(self.prompts)) for site in sites}:
            raise ValueError("Missing teacher measurements")
        if self.delta is not None:
            return b""
        records = torch.empty((len(self.prompts), len(LAYERS), D), dtype=torch.float32)
        for (site, ids), v in self.values.items():
            records[list(ids), LAYERS.index(site)] = v.cpu()
        if not records.isfinite().all():
            raise ValueError("Bad teacher activations")
        return records.numpy().astype("<f4", copy=False).tobytes()
