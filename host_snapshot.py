"""Stage a CUDA model into pinned CPU memory once while preserving tied parameters."""

import hashlib


def host_snapshot(model):
    import torch

    state = {}
    tensors = {}
    devices = set()
    for name, value in model.state_dict(keep_vars=True).items():
        if id(value) not in tensors:
            x = value.detach()
            if x.is_cuda:
                devices.add(x.device)
                cpu = torch.empty_like(x, device="cpu", pin_memory=True)
                cpu.copy_(x, non_blocking=True)
            else:
                cpu = x.cpu().clone()
            tensors[id(value)] = cpu
        state[name] = tensors[id(value)]
    for device in devices:
        torch.cuda.current_stream(device).synchronize()
    return state


def fingerprint(model, state=None):
    import torch

    if state is None:
        state = host_snapshot(model)
    h = hashlib.sha256()
    for name, _ in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(state[name].contiguous().view(torch.uint8).numpy())
    return h.hexdigest()
