"""Compare the four matched deployments early, preserving all original trials."""

from dataclasses import replace

import dense_contrast_trial as active
import dense_isolated_trial as i


def sequence():
    route = active.u
    old = tuple(route.jobs(i.v.THINK))
    mixed = tuple(active.transfer.jobs(i.v.THINK))
    earlier = {job.marker: job for job in old + mixed}
    hot = []
    for k in reversed(i.f.LAYOUTS):
        live = earlier.pop(route.marker(k, i.f.LIVE, i.v.THINK))
        combo = earlier.pop(active.transfer.marker(k, active.shared.SHARED, i.v.THINK))
        # The previous slot only serialized other independent variants. Require
        # this exact file on tools, the full tool replay and the wider baseline.
        prerequisites = (
            route.marker(k, i.f.LIVE, i.v.TOOLS),
            route.marker(k, route.a.RESET, i.v.TOOLS),
            i.v.marker(i.p.BASE, i.v.THINK),
        )
        hot.extend([replace(live, requires=prerequisites), combo])
    return tuple(hot), tuple(earlier.values())
