# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Experimental, process-local SIMT packing shortlist policy (no Triton imports).

Only static logical grids are supported. Callers retain responsibility for
pruning and benchmarking the original configurations with their usual hooks.
"""

import math
import os
from numbers import Real


ENV_VAR = "TRITON_ASCEND_SIMT_PACKING_SHORTLIST"


def grid_signature(grid):
    if not isinstance(grid, (tuple, list)) or not 1 <= len(grid) <= 3:
        return None
    for dim in grid:
        if type(dim) is not int or dim <= 0:
            return None
    return tuple(grid) + (1,) * (3 - len(grid))


def launch_options(kwargs, arg_names):
    # Grid is tracked separately, and the ordinary key covers the kernel
    # arguments selected by the user. Only support simple launch options.
    options = {}
    for k, v in kwargs.items():
        if k in ("grid", "grid_num_tiles") or k in arg_names:
            continue
        if v is not None and type(v) not in (str, bool, int, float):
            return None
        options[k] = v
    return options


def supports_packing(configs):
    factors = set()
    for config in configs:
        factor = config.kwargs.get("superblock_factor")
        if type(factor) is not int or factor <= 0 or getattr(config, "ubtune_cfg", None):
            return False
        factors.add(factor)
    return len(factors) > 1


def timing_score(timing):
    values = timing if isinstance(timing, (tuple, list)) else (timing,)
    # Profiler backends can return NumPy scalars. Preserve the comparison
    # order of Triton quantiles when a benchmark returns a sequence.
    if not values or any(isinstance(value, bool) or not isinstance(value, Real) or
                         not math.isfinite(value) or value <= 0 for value in values):
        return None
    return tuple(values)


def valid_timings(timings):
    return {config: timing for config, timing in timings.items() if timing_score(timing) is not None}


def rank_shortlist(timings):
    """Pick up to two original Config objects per factor from valid timings."""
    quota = {}
    selected = []
    for config in sorted(valid_timings(timings), key=lambda cfg: timing_score(timings[cfg])):
        factor = config.kwargs.get("superblock_factor", 1)
        if quota.get(factor, 0) < 2:
            selected.append(config)
            quota[factor] = quota.get(factor, 0) + 1
    return tuple(selected)


class PackingShortlist:
    """Keep first full rankings and per-grid winners under ordinary tuner keys.

    Grid hits validate the ordinary cache and reuse a winner without a search.
    Clear the ordinary cache after mutating configs, pruning policy, or hints
    in place, just as for stock autotuning. Grid hits do not rerun pruning.
    """

    def __init__(self):
        self.entries = {}

    @classmethod
    def from_environment(cls):
        # A tuner keeps its policy for its lifetime. Avoid inspecting the
        # environment on the kernel launch path.
        return cls() if os.getenv(ENV_VAR) == "1" else None

    def prepare(self, tuner, key, args, kwargs):
        """Return a search on a miss. On a hit restore the ordinary cache slot."""
        grid = grid_signature(kwargs.get("grid"))
        if grid is None:
            return None
        options = launch_options(kwargs, tuner.arg_names)
        if options is None:
            return None
        entry = self.entries.get(key)
        if entry is not None and (entry["cache"] is not tuner.cache or
                                  tuner.cache.get(key) is not entry["winner"] or
                                  entry["user_configs"] is not tuner.user_configs or
                                  entry["hints"] is not tuner._raw_config_hints or entry["options"] != options):
            del self.entries[key]
            if key in tuner.cache:
                # The initial lookup reused a result, so rebuild the current
                # candidate list before making a fresh selection.
                del tuner.cache[key]
                tuner.generate_key_and_configs(*args, **kwargs)
            entry = None
        if entry is None:
            # Never infer a ranking from a single pre-existing cache winner.
            if key in tuner.cache or not supports_packing(tuner.configs):
                return None
        elif grid in entry["winners"]:
            entry["winner"] = tuner.cache[key] = entry["winners"][grid]
            return None
        else:
            # Another key may have replaced tuner.configs. Pruning callbacks
            # receive a fresh list of the original objects, as in a full search.
            tuner.configs = list(entry["configs"])
        return PackingSearch(self.entries, key, entry, grid, (tuner.user_configs, tuner._raw_config_hints, options))


class PackingSearch:
    """A pending search. Publish its winner only after the reset hook succeeds."""

    def __init__(self, entries, key, entry, grid, context):
        self.entries = entries
        self.key = key
        self.entry = entry
        self.grid = grid
        self.context = context

    def candidates(self, legal):
        if self.entry is None:
            return legal
        selected = self.entry["shortlist"]
        return [cfg for cfg in legal if any(cfg is candidate for candidate in selected)] or legal

    def benchmark(self, bench, candidates, legal):
        reduced = len(candidates) < len(legal)
        try:
            timings = valid_timings(bench(candidates))
        except RuntimeError as exc:
            # _batch_bench reports exhausted compile candidates in these two
            # cases. Propagate unrelated launcher and user-hook errors.
            exhausted = ("No valid triton configs.", "All triton configs are cached compile failures.")
            if not reduced or not str(exc).startswith(exhausted):
                raise
            timings = {}
        if not timings and reduced:
            timings = valid_timings(bench(legal))
        if not timings:
            raise RuntimeError("SIMT packing autotune produced no valid timings")
        return timings

    def remember(self, cache, configs, timings, winner):
        if self.entry is None:
            user_configs, hints, options = self.context
            self.entry = dict(cache=cache, user_configs=user_configs, hints=hints, options=options,
                              configs=tuple(configs), ranking=dict(timings),
                              shortlist=rank_shortlist(timings), winners={})
            self.entries[self.key] = self.entry
        self.entry["winners"][self.grid] = winner
        self.entry["winner"] = cache[self.key] = winner
