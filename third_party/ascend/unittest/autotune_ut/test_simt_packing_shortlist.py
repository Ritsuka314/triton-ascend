# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CPU-only tests of the policy and autotuner methods without a device runtime."""

import ast
import builtins
import importlib.util
import math
import os
from pathlib import Path
from types import SimpleNamespace
import time

import pytest


RUNTIME = Path(__file__).resolve().parents[2] / 'backend' / 'runtime'
SPEC = importlib.util.spec_from_file_location('packing_policy', RUNTIME / 'simt_packing_shortlist.py')
policy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(policy)


class Config:

    def __init__(self, tile, factor=1, hook=None):
        self.kwargs = {'TILE': tile, 'superblock_factor': factor}
        self.pre_hook = hook

    def all_kwargs(self):
        return dict(self.kwargs, num_warps=1, num_stages=2)


# Execute the production run method with lightweight globals. The tests run
# without a GPU/NPU runtime and share the policy used for device launches.
TREE = ast.parse((RUNTIME / 'autotuner.py').read_text())
CLASS = next(node for node in TREE.body if isinstance(node, ast.ClassDef) and node.name == 'AutoTilingTuner')
METHODS = [node for node in CLASS.body if isinstance(node, ast.FunctionDef)
           and node.name in ('_run_autotune', '_default_block_batching')]
NAMESPACE = dict(vars(policy), os=os, time=time, builtins=builtins,
                 _remove_deprecated_npu_options=lambda kwargs: dict(kwargs),
                 knobs=SimpleNamespace(autotuning=SimpleNamespace(print=False)))
exec(compile(ast.Module(body=METHODS, type_ignores=[]), str(RUNTIME / 'autotuner.py'), 'exec'), NAMESPACE)


class Tuner:
    _run_autotune = NAMESPACE['_run_autotune']
    _default_block_batching = NAMESPACE['_default_block_batching']

    def __init__(self, configs):
        self.configs = self.user_configs = configs
        self.cache = {}
        self._packing_shortlist = policy.PackingShortlist.from_environment()
        self.key = ('shape',)
        self.arg_names = ['x']
        self.is_simt_mode = True
        self.enable_ubtuner = False
        self.auto_gen_config = False
        self._raw_config_hints = {}
        self.cache_results = True
        self.auto_profile_dir = None
        self._user_config_diagnostics = None
        self.trials = []
        self.launches = []
        self.resets = []
        self.legal = lambda configs: configs
        self.timing = lambda cfg, grid: (cfg.kwargs['TILE'],) * 3
        self.fn = SimpleNamespace(run=lambda *args, **kwargs: self.launches.append((args, kwargs)) or 'output')
        self.pre_hook = lambda args, reset_only=False: self.resets.append((args, reset_only))

    def generate_key_and_configs(self, *args, **kwargs):
        self.nargs = dict(zip(self.arg_names, args))
        return self.key

    def _inject_grid_num_tiles(self, kwargs):
        pass

    def prune_configs(self, kwargs):
        return self.legal(self.configs)

    def _batch_bench(self, *args, configs, **kwargs):
        self.trials.append(tuple(configs))
        return {cfg: self.timing(cfg, kwargs['grid']) for cfg in configs}

    def _record_user_timings(self, timings):
        pass

    def _record_user_config(self, config, status, detail="", exc=None):
        pass

    def check_disk_cache(self, key, configs, benchmark):
        self.disk_calls = getattr(self, 'disk_calls', 0) + 1
        benchmark()
        return False


def configs():
    return [Config(tile, factor) for factor in (1, 2, 4) for tile in (1, 2, 3)]


def test_top_two_per_factor_preserves_objects_and_stable_ties():
    cfgs = configs()
    result = policy.rank_shortlist({cfg: (cfg.kwargs['TILE'], 1, 2) for cfg in cfgs})
    assert result == tuple(cfgs[0::3] + cfgs[1::3])
    assert {factor: sum(cfg.kwargs['superblock_factor'] == factor for cfg in result)
            for factor in (1, 2, 4)} == {1: 2, 2: 2, 4: 2}


@pytest.mark.parametrize('timing', [0, -1, math.nan, math.inf, (), (1, math.inf), '1', None, True])
def test_invalid_timings(timing):
    assert policy.valid_timings({Config(1): timing}) == {}


@pytest.mark.parametrize('grid', [None, lambda meta: (_ for _ in ()).throw(AssertionError()), (), (0,), (-1,),
                                 (True,), (1.0,), (1, 2, 3, 4)])
def test_unsupported_grid_never_evaluated(grid):
    assert policy.grid_signature(grid) is None


def test_grid_defaults():
    assert policy.grid_signature([2]) == policy.grid_signature((2, 1, 1)) == (2, 1, 1)


def test_full_search_then_retime_then_hits_and_original_ranking(monkeypatch):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    original = object()
    assert tuner._run_autotune(original, grid=(2, 3, 4)) == 'output'
    entry = tuner._packing_shortlist.entries[tuner.key]
    ranking = dict(entry['ranking'])
    assert len(tuner.trials[0]) == 9 and not hasattr(tuner, 'disk_calls')
    tuner.timing = lambda cfg, grid: (10 - cfg.kwargs['TILE'],) * 3
    tuner._run_autotune(original, grid=(8, 3, 4))
    assert len(tuner.trials[1]) == 6
    assert tuner.best_config.kwargs['TILE'] == 2
    assert entry['ranking'] == ranking
    assert tuner.launches[-1][0][0] is original
    assert tuner.launches[-1][1]['TILE'] == 2
    tuner._run_autotune(original, grid=(8, 3, 4))
    tuner._run_autotune(original, grid=(2, 3, 4))
    assert len(tuner.trials) == len(tuner.resets) == 2
    assert tuner.best_config.kwargs['TILE'] == 1
    assert all(reset for _, reset in tuner.resets)


def test_pruning_applies_on_grid_changes(monkeypatch):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    tuner._run_autotune(grid=(1,))
    tuner.legal = lambda cfgs: [cfg for cfg in cfgs if cfg.kwargs['TILE'] != 1]
    tuner._run_autotune(grid=(2,))
    assert len(tuner.trials[-1]) == 3
    assert all(cfg.kwargs['TILE'] == 2 for cfg in tuner.trials[-1])
    # When every shortlisted candidate is pruned, a full legal search remains.
    tuner.legal = lambda cfgs: [cfg for cfg in cfgs if cfg.kwargs['TILE'] == 3]
    tuner._run_autotune(grid=(3,))
    assert len(tuner.trials[-1]) == 3 and tuner.best_config.kwargs['TILE'] == 3


def test_failed_shortlist_timings_retry_full_without_replacing_ranking(monkeypatch):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    tuner._run_autotune(grid=(1,))
    ranking = dict(tuner._packing_shortlist.entries[tuner.key]['ranking'])
    tuner.timing = lambda cfg, grid: 1 if cfg.kwargs['TILE'] == 3 else math.inf
    tuner._run_autotune(grid=(2,))
    assert [len(trial) for trial in tuner.trials] == [9, 6, 9]
    assert tuner.best_config.kwargs['TILE'] == 3
    assert tuner._packing_shortlist.entries[tuner.key]['ranking'] == ranking


def test_all_invalid_timings_do_not_cache(monkeypatch):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    tuner.timing = lambda cfg, grid: math.nan
    with pytest.raises(RuntimeError, match='no valid timings'):
        tuner._run_autotune(grid=(1,))
    assert tuner.cache == {} and tuner._packing_shortlist.entries == {}


@pytest.mark.parametrize('clear', [lambda tuner: tuner.cache.clear(), lambda tuner: setattr(tuner, 'cache', {}),
                                   lambda tuner: tuner.cache.update({tuner.key: Config(99)})])
def test_cache_invalidation(monkeypatch, clear):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    tuner._run_autotune(grid=(1,))
    clear(tuner)
    tuner._run_autotune(grid=(2,))
    assert [len(trial) for trial in tuner.trials] == [9, 9]


def test_distinct_keys_keep_separate_rankings(monkeypatch):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    tuner._run_autotune(grid=(1,))
    tuner.key = ('other',)
    tuner.configs = configs()
    tuner._run_autotune(grid=(2,))
    tuner.key = ('shape',)
    tuner._run_autotune(grid=(3,))
    assert [len(trial) for trial in tuner.trials] == [9, 9, 6]
    assert all(cfg in tuner.user_configs for cfg in tuner.trials[-1])


@pytest.mark.parametrize('unsupported', ['disabled', 'callable', 'simd', 'factor', 'ubtuner'])
def test_stock_paths(monkeypatch, unsupported):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    if unsupported == 'disabled':
        monkeypatch.delenv(policy.ENV_VAR)
    tuner = Tuner(configs())
    grid = (1,)
    if unsupported == 'callable':
        grid = lambda meta: (_ for _ in ()).throw(AssertionError('must not evaluate'))
    elif unsupported == 'simd':
        tuner.is_simt_mode = False
    elif unsupported == 'factor':
        tuner.configs[0].kwargs['superblock_factor'] = 'auto'
    elif unsupported == 'ubtuner':
        tuner.enable_ubtuner = True
    tuner._run_autotune(grid=grid)
    tuner._run_autotune(grid=grid)
    assert len(tuner.trials) == tuner.disk_calls == 1
    assert not getattr(getattr(tuner, '_packing_shortlist', None), 'entries', {})


def test_existing_stock_cache_does_not_invent_ranking(monkeypatch):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    tuner.cache[tuner.key] = tuner.configs[2]
    tuner._run_autotune(grid=(1,))
    tuner._run_autotune(grid=(2,))
    assert tuner.trials == [] and tuner._packing_shortlist.entries == {}


def test_grid_hit_skips_candidate_validation_and_pruning(monkeypatch):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    tuner._run_autotune(grid=(1,))
    tuner.legal = lambda configs: (_ for _ in ()).throw(AssertionError('must not prune a hit'))
    monkeypatch.setattr(policy, 'supports_packing', lambda configs: (_ for _ in ()).throw(AssertionError()))
    tuner._run_autotune(grid=(1,))
    assert len(tuner.trials) == 1


def test_disabled_does_not_inspect_grid(monkeypatch):
    monkeypatch.delenv(policy.ENV_VAR, raising=False)
    monkeypatch.setattr(policy, 'grid_signature', lambda grid: (_ for _ in ()).throw(AssertionError()))
    tuner = Tuner(configs())
    tuner._run_autotune(grid=(1,))


@pytest.mark.parametrize('message', ['No valid triton configs. compile failure',
                                   'All triton configs are cached compile failures.'])
def test_failed_shortlist_compilation_retries_full(monkeypatch, message):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    tuner._run_autotune(grid=(1,))
    original_bench = tuner._batch_bench

    def bench(*args, configs, **kwargs):
        if len(configs) == 6:
            raise RuntimeError(message)
        return original_bench(*args, configs=configs, **kwargs)

    tuner._batch_bench = bench
    tuner._run_autotune(grid=(2,))
    assert len(tuner.trials[-1]) == 9


def test_fallback_preserves_first_ranking(monkeypatch):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    tuner._run_autotune(grid=(1,))
    ranking = tuner._packing_shortlist.entries[tuner.key]['ranking']
    tuner.legal = lambda configs: [cfg for cfg in configs if cfg.kwargs['TILE'] == 3]
    tuner._run_autotune(grid=(2,))
    assert tuner._packing_shortlist.entries[tuner.key]['ranking'] is ranking


@pytest.mark.parametrize('scope', ['one_config', 'one_factor', 'no_factors', 'generated', 'hints_only'])
def test_narrow_scope_preserves_stock(monkeypatch, scope):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    if scope == 'one_config':
        tuner.configs = tuner.user_configs = [Config(1, 2)]
    elif scope == 'one_factor':
        tuner.configs = tuner.user_configs = [Config(tile, 2) for tile in (1, 2, 3)]
    elif scope == 'no_factors':
        for cfg in tuner.configs:
            cfg.kwargs.pop('superblock_factor')
    elif scope == 'generated':
        tuner.auto_gen_config = True
    else:
        tuner.user_configs = []
        tuner.auto_gen_config = True
    tuner._run_autotune(grid=(1,))
    tuner._run_autotune(grid=(2,))
    assert not getattr(getattr(tuner, '_packing_shortlist', None), 'entries', {})
    if scope == 'one_config':
        assert tuner.trials == []
    else:
        assert len(tuner.trials) == tuner.disk_calls == 1


def test_user_prune_error_propagates_once(monkeypatch):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    tuner._run_autotune(grid=(1,))
    calls = []
    def prune(configs):
        calls.append(True)
        raise ValueError('user pruning error')
    tuner.legal = prune
    with pytest.raises(ValueError, match='user pruning error'):
        tuner._run_autotune(grid=(2,))
    assert calls == [True]


def test_profiler_timings_and_list_prune_callback(monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setenv(policy.ENV_VAR, "1")
    tuner = Tuner(configs())
    tuner.legal = lambda candidates: candidates.copy()
    tuner.timing = lambda cfg, grid: np.float64(cfg.kwargs["TILE"])
    tuner._run_autotune(grid=(1,))
    tuner._run_autotune(grid=(2,))
    assert [len(trial) for trial in tuner.trials] == [9, 6]
    assert tuner.best_config.kwargs["TILE"] == 1


def test_reset_error_does_not_publish_winner(monkeypatch):
    monkeypatch.setenv(policy.ENV_VAR, "1")
    tuner = Tuner(configs())

    def fail_reset(args, reset_only):
        raise RuntimeError("reset failed")

    tuner.pre_hook = fail_reset
    with pytest.raises(RuntimeError, match="reset failed"):
        tuner._run_autotune(grid=(1,))
    assert not tuner.cache and not tuner._packing_shortlist.entries


def test_policy_is_fixed_at_construction(monkeypatch):
    monkeypatch.delenv(policy.ENV_VAR, raising=False)
    stock = Tuner(configs())
    monkeypatch.setenv(policy.ENV_VAR, '1')
    enabled = Tuner(configs())
    monkeypatch.delenv(policy.ENV_VAR)
    for tuner in (stock, enabled):
        tuner._run_autotune(grid=(1,))
        tuner._run_autotune(grid=(2,))
    assert [len(trial) for trial in stock.trials] == [9]
    assert [len(trial) for trial in enabled.trials] == [9, 6]


def test_changed_launch_options_start_a_new_search(monkeypatch):
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    for limit in (1024, 2048, 2048):
        tuner._run_autotune(grid=(1,), simt_stack_limit=limit)
    assert [len(trial) for trial in tuner.trials] == [9, 9]


def test_packing_demo(monkeypatch):
    """Demonstrate a factor change and reuse with synthetic timing scores."""
    monkeypatch.setenv(policy.ENV_VAR, '1')
    tuner = Tuner(configs())
    tuner.timing = lambda cfg, grid: 1 + abs(cfg.kwargs['superblock_factor'] - grid[0]) * 10 + cfg.kwargs['TILE']
    observations = []
    for x in (1, 4, 4, 1):
        before = len(tuner.trials)
        tuner._run_autotune(grid=(x,))
        trials = sum(len(batch) for batch in tuner.trials[before:])
        factor = tuner.best_config.kwargs['superblock_factor']
        print(f'grid=({x},)   candidates timed={trials}   best factor={factor}')
        observations.append((trials, factor))
    assert observations == [(9, 1), (6, 4), (0, 4), (0, 1)]
