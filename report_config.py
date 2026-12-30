"""Memoize repeated configuration checks only during aggregate rendering."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps

_pending = ContextVar("report_configurations", default=None)


@contextmanager
def snapshot():
    """Rebuild each configuration from source before returning a report."""
    seen = {}
    token = _pending.set(seen)
    try:
        yield
    finally:
        _pending.reset(token)
    # Even when reports are nested, the recheck must bypass cached copies.
    token = _pending.set(None)
    try:
        for (fn, args), value in seen.items():
            if fn(*args) != value:
                raise ValueError(
                    f"Changed report configuration in {fn.__module__}.{fn.__qualname__}"
                )
    finally:
        _pending.reset(token)


def configuration(fn):
    """Keep ordinary jobs and checks outside the report context uncached."""

    @wraps(fn)
    def check(*args, **kwargs):
        store = _pending.get()
        if store is None or kwargs:
            return fn(*args, **kwargs)
        key = (fn, args)
        if key not in store:
            store[key] = deepcopy(fn(*args))
        return deepcopy(store[key])

    return check
