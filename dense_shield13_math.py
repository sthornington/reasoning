"""Estimate one static input update from identical, unperturbed layer inputs."""

JOINT, NO_PLAY, TOOLS, SCALE = ARMS = ("joint", "no-play", "tools", "scaled")
REASON, PLAY, SEARCH = TASKS = ("reason", "games", "search")
WEIGHT = {REASON: 0.25, PLAY: 0.25, SEARCH: 0.5}
RIDGE = 0.01


def panels(x):
    if x.ndim != 3 or x.shape[:2] != (1000, 6):
        raise ValueError("Unexpected capture")
    # Last 48 rows are observer checks only.
    return (
        {REASON: x[:384], PLAY: x[768:860], SEARCH: x[384:512]},
        {REASON: x[512:704], PLAY: x[860:952], SEARCH: x[704:768]},
    )


def flatten(group):
    if group.ndim != 3 or group.shape[1] != 6 or not len(group):
        raise ValueError("Unexpected sample")
    weights = group.new_tensor([0.5] + [0.1] * 5) / len(group)
    return (group * weights.sqrt()[None, :, None]).flatten(0, 1)


def solve(x, y, penalty):
    import torch

    if x.ndim != 2 or y.shape != (len(x), 4) or not penalty > 0:
        raise ValueError("Invalid coordinate targets")
    gram = x @ x.T
    gram.diagonal().add_(penalty)
    beta = torch.cholesky_solve(y, torch.linalg.cholesky(gram))
    delta = beta.T @ x
    err = x.T @ (x @ delta.T - y) + penalty * delta.T
    if (
        not torch.isfinite(delta).all()
        or not torch.isfinite(err).all()
        or torch.linalg.norm(err) > 1e-6 * torch.linalg.norm(x.T @ y) + 1e-10
    ):
        raise ValueError("Unstable ridge solution")
    return delta


def learn(train, base, full):
    import torch

    if (
        base.shape != full.shape
        or base.ndim != 2
        or len(base) != 4
        or set(train) != set(TASKS)
    ):
        raise ValueError("Expected four common output factors")
    batch = {key: flatten(train[key].double()) for key in TASKS}
    change = full.double() - base.double()
    if not torch.linalg.norm(change) > 0:
        raise ValueError("No change to fit")
    t = batch[SEARCH] * (0.5**0.5)
    r, g = batch[REASON] * 0.5, batch[PLAY] * 0.5
    n = len(t) + len(r) + len(g)
    penalty = RIDGE * (t.square().sum() + r.square().sum() + g.square().sum()) / n

    def fit(*protect):
        x = torch.cat((t, *protect))
        y = x.new_zeros(len(x), 4)
        y[: len(t)] = t @ change.T
        return (base.double() + solve(x, y, penalty)).half().double()

    result = {JOINT: fit(r, g), NO_PLAY: fit(r * 2**0.5), TOOLS: fit()}
    size = torch.linalg.norm(result[JOINT] - base)
    ratio = size / torch.linalg.norm(change)
    result[SCALE] = (base + ratio * change).half().double()
    actual = torch.linalg.norm(result[SCALE] - base) / size
    if (
        not 0 < ratio < 1
        or not abs(actual - 1) < 1e-3
        or any(not torch.isfinite(val).all() for val in result.values())
    ):
        raise ValueError("Invalid scale control")
    return result, [float(penalty), float(ratio), float(actual)]


def power(x, delta, out):
    if delta.ndim != 2 or len(delta) != 4 or out.ndim != 2 or out.shape[1] != 4:
        raise ValueError("Incompatible outputs")
    z = x @ delta.T
    return ((z @ (out.T @ out)) * z).sum()


def measure(held, base, full, out, models):
    import torch

    if set(models) != set(ARMS) or set(held) != set(TASKS):
        raise ValueError("Missing held panel")
    scores = {arm: [] for arm in ARMS}
    for key in TASKS:
        x = flatten(held[key].double())
        ref = power(x, full - base, out)
        if not ref > 0 or not torch.isfinite(ref):
            raise ValueError("Unmeasurable change")
        target = full if key == SEARCH else base
        for arm in ARMS:
            value = power(x, models[arm] - target, out) / ref
            if not value >= 0 or not torch.isfinite(value):
                raise ValueError("Invalid relative energy")
            scores[arm].append(float(value))
    return scores


def weighted(values):
    return sum(WEIGHT[k] * z for k, z in zip(TASKS, values, strict=True))
