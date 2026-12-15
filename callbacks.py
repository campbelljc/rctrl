## rctrl

import math
from numbers import Number
from functools import partial

import ray
# pyrefly: ignore [missing-import]
from ray.rllib.callbacks.callbacks import RLlibCallback

from gen_envs.target_schema import *
from gen_envs.scales import OBSERVATION_ASINH_ABS_THRESHOLDS
from gen_envs.affordability_diagnostics import AFFORDABILITY_PREFIX, summarize_affordability_diagnostics

OBSERVATION_CLIP_COUNT_PREFIX = 'observation_clip_count/'
OBSERVATION_CLIP_TOTAL_PREFIX = 'observation_clip_total/'
OBSERVATION_ASINH_PREFIX = 'observation_asinh/'


def _threshold_metric_name(threshold):
    return str(threshold).replace('.', '_')

def log_observation_diagnostics(metrics_logger, ride_env):
    if not hasattr(ride_env, 'drain_observation_diagnostics'):
        return
    diagnostics = ride_env.drain_observation_diagnostics()
    for feature_name, values in diagnostics['clipping'].items():
        metrics_logger.log_value(f'{OBSERVATION_CLIP_COUNT_PREFIX}{feature_name}', values['clipped'], reduce='sum')
        metrics_logger.log_value(f'{OBSERVATION_CLIP_TOTAL_PREFIX}{feature_name}', values['count'], reduce='sum')

    sum_fields = ['count', 'raw_sum', 'raw_abs_sum', 'raw_sq_sum', 'normalized_abs_sum', 'normalized_sq_sum']
    for feature_name, values in diagnostics['asinh'].items():
        prefix = f'{OBSERVATION_ASINH_PREFIX}{feature_name}/'
        for field in sum_fields:
            metrics_logger.log_value(f'{prefix}{field}', values[field], reduce='sum')
        for field, reduction in (('scale', 'max'), ('raw_min', 'min'), ('raw_max', 'max'), ('normalized_abs_max', 'max')):
            metrics_logger.log_value(f'{prefix}{field}', values[field], reduce=reduction)
        for threshold, count in values['tail_counts'].items():
            threshold_name = _threshold_metric_name(threshold)
            metrics_logger.log_value(f'{prefix}normalized_abs_ge_{threshold_name}_count', count, reduce='sum')

def compile_observation_diagnostics(env_runner_results):
    clipping = {}
    for key, clipped in tuple(env_runner_results.items()):
        if not key.startswith(OBSERVATION_CLIP_COUNT_PREFIX):
            continue
        feature_name = key[len(OBSERVATION_CLIP_COUNT_PREFIX):]
        total_key = f'{OBSERVATION_CLIP_TOTAL_PREFIX}{feature_name}'
        clipped = float(clipped)
        total = float(env_runner_results.get(total_key, 0.0))
        if not math.isfinite(clipped) or not math.isfinite(total) or total <= 0.0:
            continue
        rate = float(clipped) / total
        clipping[feature_name] = {
            'clipped': int(clipped),
            'count': int(total),
            'rate': rate,
        }

    asinh_features = set()
    for key in env_runner_results:
        if not key.startswith(OBSERVATION_ASINH_PREFIX):
            continue
        suffix = key[len(OBSERVATION_ASINH_PREFIX):]
        feature_name, separator, _ = suffix.partition('/')
        if separator:
            asinh_features.add(feature_name)

    asinh = {}
    for feature_name in sorted(asinh_features):
        prefix = f'{OBSERVATION_ASINH_PREFIX}{feature_name}/'
        count = float(env_runner_results.get(f'{prefix}count', 0.0))
        if not math.isfinite(count) or count <= 0.0:
            continue
        raw_sq_mean = float(env_runner_results[f'{prefix}raw_sq_sum']) / count
        normalized_sq_mean = float(env_runner_results[f'{prefix}normalized_sq_sum']) / count
        summary = {
            'scale': float(env_runner_results[f'{prefix}scale']),
            'count': int(count),
            'raw_mean': float(env_runner_results[f'{prefix}raw_sum']) / count,
            'raw_abs_mean': float(env_runner_results[f'{prefix}raw_abs_sum']) / count,
            'raw_rms': math.sqrt(max(0.0, raw_sq_mean)),
            'raw_min': float(env_runner_results[f'{prefix}raw_min']),
            'raw_max': float(env_runner_results[f'{prefix}raw_max']),
            'normalized_abs_mean': float(env_runner_results[f'{prefix}normalized_abs_sum']) / count,
            'normalized_rms': math.sqrt(max(0.0, normalized_sq_mean)),
            'normalized_abs_max': float(env_runner_results[f'{prefix}normalized_abs_max']),
            'normalized_abs_tail_fractions': {},
        }
        for threshold in OBSERVATION_ASINH_ABS_THRESHOLDS:
            threshold_name = _threshold_metric_name(threshold)
            tail_count = float(env_runner_results.get(f'{prefix}normalized_abs_ge_{threshold_name}_count', 0.0))
            fraction = tail_count / count
            summary['normalized_abs_tail_fractions'][str(threshold)] = fraction
        asinh[feature_name] = summary

    # Keep the compiled summary as the single logged copy of these diagnostics.
    # The raw accumulators are still collected and reduced by the metrics logger.
    for key in tuple(env_runner_results):
        if key.startswith((OBSERVATION_CLIP_COUNT_PREFIX, OBSERVATION_CLIP_TOTAL_PREFIX, OBSERVATION_ASINH_PREFIX)):
            del env_runner_results[key]

    return {
        'clipping': clipping,
        'asinh': asinh,
    }

def append_constraint_batch(history, batch_wins, batch_episodes, window_size):
    updated = [[float(wins), int(episodes)] for wins, episodes in history]
    if batch_episodes > 0:
        updated.append([batch_wins, batch_episodes])

    total_episodes = sum(episodes for _, episodes in updated)
    while updated and total_episodes > window_size:
        excess = total_episodes - window_size
        oldest_wins, oldest_episodes = updated[0]
        if oldest_episodes <= excess:
            updated.pop(0)
            total_episodes -= oldest_episodes
            continue
        retained_episodes = oldest_episodes - excess
        retained_wins = oldest_wins * retained_episodes / oldest_episodes
        updated[0] = [retained_wins, retained_episodes]
        total_episodes = window_size

    rolling_wins = sum(wins for wins, _ in updated)
    return updated, rolling_wins, total_episodes

def constraint_recovery_window(history, batch_wins, batch_episodes, window_ready, win_rate, target_win_rate, win_rate_margin, min_episodes):
    # start a new confirmation window whenever the main window loses its surplus
    if not window_ready:
        return [], 0, math.nan, False
    if win_rate < target_win_rate + win_rate_margin:
        return [], 0, math.nan, False
    history, wins, episodes = append_constraint_batch(history, batch_wins, batch_episodes, min_episodes)
    recovery_win_rate = wins / episodes if episodes else math.nan
    recovered = episodes >= min_episodes and recovery_win_rate >= target_win_rate + win_rate_margin
    return history, episodes, recovery_win_rate, recovered

def set_env_runner_constraint_multipliers(env_runner, constraint, constraint_multipliers):
    if env_runner.env is None:
        return 0
    vector_env = env_runner.env.unwrapped
    updated_envs = 0
    for sub_env in vector_env.envs:
        ride_env = sub_env.unwrapped
        ride_env.set_constraint_multipliers(constraint, constraint_multipliers)
        updated_envs += 1
    return updated_envs

class RideCallback(RLlibCallback):
    def __init__(self):
        super().__init__()
        self.constraint_multipliers = {constraint: {} for constraint in CONSTRAINT_MODES}
        self.constraint_history = {constraint: {} for constraint in CONSTRAINT_MODES}
        self.base_win_history = []
        self.constraint_recovery_history = {constraint: {} for constraint in CONSTRAINT_MODES}
        self.constraint_target_win_rate = 0.0
        self.fixed_constraint_multiplier = None

    def _initialize_constraint(self, constraint, env_config):
        modes = CONSTRAINT_MODES[constraint]
        initial_multiplier = env_config["constraint_initial_multiplier"]
        self.fixed_constraint_multiplier = float(initial_multiplier) if env_config.get("use_fixed_constraint_multiplier", False) else None
        if self.fixed_constraint_multiplier is not None:
            assert math.isfinite(self.fixed_constraint_multiplier)
            assert 0.0 <= self.fixed_constraint_multiplier <= env_config["constraint_max_multiplier"]
        multipliers = {mode: initial_multiplier for mode in modes}
        history = {mode: [] for mode in modes}
        self.constraint_multipliers[constraint] = multipliers
        self.constraint_history[constraint] = history
        self.constraint_recovery_history[constraint] = {mode: [] for mode in modes}

    def get_constraint_target_state(self):
        return {
            "base_win_history": [list(batch) for batch in self.base_win_history],
            "target_win_rate": self.constraint_target_win_rate,
        }

    def set_constraint_target_state(self, state, env_config):
        self.base_win_history, _, _ = append_constraint_batch(
            state["base_win_history"], 0.0, 0, env_config["constraint_win_rate_window"],
        )
        self.constraint_target_win_rate = state["target_win_rate"]

    def get_constraint_state(self, constraint):
        multipliers = self.constraint_multipliers[constraint]
        history = self.constraint_history[constraint]
        if not multipliers:
            return {}
        return {
            "multipliers": dict(multipliers),
            "history": {condition: [list(batch) for batch in batches] for condition, batches in history.items()},
            "recovery_history": { mode: [list(batch) for batch in batches] for mode, batches in self.constraint_recovery_history[constraint].items() },
        }

    def set_constraint_state(self, constraint, state, env_config):
        if not state:
            self._initialize_constraint(constraint, env_config)
            return
        
        modes = CONSTRAINT_MODES[constraint]
        assert set(state["multipliers"]) == set(modes)
        assert set(state["history"]) == set(modes)

        self._initialize_constraint(constraint, env_config)
        multipliers = self.constraint_multipliers[constraint]
        histories = self.constraint_history[constraint]
        max_multiplier = env_config["constraint_max_multiplier"]
        window_size = env_config["constraint_win_rate_window"]
        for mode in modes:
            # The experiment config is authoritative even when a checkpoint
            # contains adaptive or stale multiplier values. Keep its histories.
            multiplier = self.fixed_constraint_multiplier if self.fixed_constraint_multiplier is not None else state["multipliers"][mode]
            assert 0.0 <= multiplier <= max_multiplier
            history, _, rolling_episodes = append_constraint_batch(state["history"][mode], 0.0, 0, window_size)
            assert rolling_episodes <= window_size
            multipliers[mode] = multiplier
            histories[mode] = history

        recovery_history = state["recovery_history"]
        assert set(recovery_history) == set(modes)
        recovery_window_size = env_config.get("constraint_recovery_min_episodes", 32)
        for mode in modes:
            history, _, _ = append_constraint_batch(recovery_history[mode], 0.0, 0, recovery_window_size)
            self.constraint_recovery_history[constraint][mode] = history

    def _enforce_fixed_constraint_multiplier(self, constraint):
        if self.fixed_constraint_multiplier is None:
            return False
        multipliers = self.constraint_multipliers[constraint]
        changed = any(multipliers.get(mode) != self.fixed_constraint_multiplier for mode in CONSTRAINT_MODES[constraint])
        multipliers.update({mode: self.fixed_constraint_multiplier for mode in CONSTRAINT_MODES[constraint]})
        return changed

    def synchronize_constraint_multipliers(self, algorithm, constraint):
        self._enforce_fixed_constraint_multiplier(constraint)
        multipliers = self.constraint_multipliers[constraint]
        if not multipliers:
            return
        algorithm.env_runner_group.foreach_env_runner(partial(set_env_runner_constraint_multipliers, constraint=constraint, constraint_multipliers=dict(multipliers)))

    def _update_constraint_modes(self, algorithm, result, constraint):
        target = result["constraint_target_state"]
        target_win_rate = target["target_win_rate"]
        recovery_decrease_factor = target["recovery_decrease_factor"]
        env_config = algorithm.config.env_config
        multipliers = self.constraint_multipliers[constraint]
        histories = self.constraint_history[constraint]
        if not multipliers:
            self._initialize_constraint(constraint, env_config)
            multipliers = self.constraint_multipliers[constraint]
            histories = self.constraint_history[constraint]

        env_runner_results = result.get("env_runners", {})
        window_size = env_config["constraint_win_rate_window"]
        min_episodes = env_config["constraint_min_episodes"]
        max_multiplier = env_config["constraint_max_multiplier"]
        dual_lr = env_config["constraint_dual_lr"]
        shared_multiplier = env_config.get("use_shared_constraint_multiplier", False)
        mode_results = {}
        observed_win_rates = {}
        multiplier_changed = self._enforce_fixed_constraint_multiplier(constraint)
        
        for mode in CONSTRAINT_MODES[constraint]:
            metric_prefix = f"{constraint}_constraint_{mode}"
            batch_wins = float(env_runner_results.get(f"{metric_prefix}_wins", 0.0))
            batch_episodes_value = env_runner_results.get(f"{metric_prefix}_episodes", 0.0)
            if not math.isfinite(batch_wins) or not math.isfinite(batch_episodes_value):
                assert not math.isfinite(batch_wins)
                assert not math.isfinite(batch_episodes_value)
                batch_wins = 0.0
                batch_episodes = 0
            else:
                batch_episodes = int(batch_episodes_value)
                assert batch_episodes_value == batch_episodes
                assert 0.0 <= batch_wins <= batch_episodes
            history, rolling_wins, rolling_episodes = append_constraint_batch(histories[mode], batch_wins, batch_episodes, window_size)
            histories[mode] = history
            window_win_rate = rolling_wins / rolling_episodes if rolling_episodes > 0 else math.nan
            window_ready = rolling_episodes >= min_episodes
            update_applied = target["target_ready"] and window_ready and not shared_multiplier and self.fixed_constraint_multiplier is None
            multiplier_before = multipliers[mode]
            recovery_episodes = 0
            recovery_win_rate = math.nan
            recovered = False
            if recovery_decrease_factor > 1.0:
                (
                    recovery_history,
                    recovery_episodes,
                    recovery_win_rate,
                    recovered,
                ) = constraint_recovery_window(
                    self.constraint_recovery_history[constraint][mode],
                    batch_wins,
                    batch_episodes,
                    update_applied,
                    window_win_rate,
                    target_win_rate,
                    target["recovery_win_rate_margin"],
                    target["recovery_min_episodes"],
                )
                self.constraint_recovery_history[constraint][mode] = recovery_history
            else:
                self.constraint_recovery_history[constraint][mode] = []
            effective_dual_lr = dual_lr * (recovery_decrease_factor if recovered else 1.0)
            if update_applied:
                multiplier_after = min(max_multiplier, max(0.0, multiplier_before + effective_dual_lr * (target_win_rate - window_win_rate)))
                multipliers[mode] = multiplier_after
                multiplier_changed |= multiplier_after != multiplier_before
            else:
                multiplier_after = multiplier_before
            if math.isfinite(window_win_rate):
                observed_win_rates[mode] = window_win_rate
            mode_results[mode] = {
                "batch_wins": batch_wins,
                "batch_episodes": batch_episodes,
                "rolling_wins": rolling_wins,
                "rolling_episodes": rolling_episodes,
                "window_win_rate": window_win_rate,
                "window_ready": window_ready,
                "target_win_rate": target_win_rate,
                "update_applied": update_applied,
                "multiplier_before": multiplier_before,
                "multiplier_after": multiplier_after,
                "recovery_episodes": recovery_episodes,
                "recovery_win_rate": recovery_win_rate,
                "fast_decrease_applied": recovered,
                "effective_dual_lr": effective_dual_lr,
            }
        if multiplier_changed:
            self.synchronize_constraint_multipliers(algorithm, constraint)
        result[f"{constraint}_constraint"] = {
            "multipliers": dict(multipliers),
            "observed_win_rates": observed_win_rates,
            "modes": mode_results,
        }

    def _update_shared_constraint_multiplier(self, algorithm, result):
        env_config = algorithm.config.env_config
        target = result["constraint_target_state"]
        mode_results = [
            mode_result
            for constraint in CONSTRAINT_MODES
            for mode_result in result[f"{constraint}_constraint"]["modes"].values()
        ]
        multipliers = {
            multiplier
            for values in self.constraint_multipliers.values()
            for multiplier in values.values()
        }
        assert len(multipliers) == 1
        multiplier_before = next(iter(multipliers))
        # Pool the existing per-condition windows, excluding base episodes.
        # Wait for every condition so an unseen goal cannot be omitted from
        # the aggregate constraint. Update once per iteration, not per goal.
        rolling_wins = sum(mode["rolling_wins"] for mode in mode_results)
        rolling_episodes = sum(mode["rolling_episodes"] for mode in mode_results)
        win_rate = rolling_wins / rolling_episodes if rolling_episodes else math.nan
        update_applied = target["target_ready"] and all(mode["window_ready"] for mode in mode_results) and self.fixed_constraint_multiplier is None
        multiplier_after = multiplier_before
        if update_applied:
            multiplier_after = min(env_config["constraint_max_multiplier"], max(
                0.0,
                multiplier_before + env_config["constraint_dual_lr"] * (target["target_win_rate"] - win_rate),
            ))
        for constraint, modes in CONSTRAINT_MODES.items():
            for mode in modes:
                self.constraint_multipliers[constraint][mode] = multiplier_after
                result[f"{constraint}_constraint"]["modes"][mode].update({
                    "update_applied": update_applied,
                    "multiplier_before": multiplier_before,
                    "multiplier_after": multiplier_after,
                })
            result[f"{constraint}_constraint"]["multipliers"] = dict(self.constraint_multipliers[constraint])
            if multiplier_after != multiplier_before:
                self.synchronize_constraint_multipliers(algorithm, constraint)
        result["shared_constraint"] = {
            "rolling_wins": rolling_wins,
            "rolling_episodes": rolling_episodes,
            "window_win_rate": win_rate,
            "target_win_rate": target["target_win_rate"],
            "update_applied": update_applied,
            "multiplier_before": multiplier_before,
            "multiplier_after": multiplier_after,
        }

    def on_algorithm_init(self, *, algorithm, metrics_logger=None, **kwargs):
        env_config = algorithm.config.env_config
        self.base_win_history = []
        self.constraint_target_win_rate = 0.0
        for constraint in CONSTRAINT_MODES:
            self._initialize_constraint(constraint, env_config)

    def on_env_runners_recreated(self, *, algorithm, env_runner_group, env_runner_indices, is_evaluation, **kwargs):
        # Recreated environments start with configured defaults, even when the
        # driver's current multipliers are unchanged (for example, at a bound).
        for constraint, multipliers in self.constraint_multipliers.items():
            self._enforce_fixed_constraint_multiplier(constraint)
            if multipliers:
                env_runner_group.foreach_env_runner(
                    partial(set_env_runner_constraint_multipliers, constraint=constraint, constraint_multipliers=dict(multipliers)),
                    remote_worker_ids=env_runner_indices,
                    local_env_runner=False,
                )

    def on_episode_step(self, *, episode, env_runner, metrics_logger, env, env_index, rl_module, **kwargs):
        episode.custom_data.setdefault("last_actions", []).append(episode.get_actions(-1))

    def _on_episode_end(self, episode, metrics_logger, ride_env, values):
        pass

    def _should_log_episode_value(self, name, value):
        if name == "matrix" or "action_mask" in name:
            return False
        return isinstance(value, Number)

    def on_episode_end(self, *, episode, env_runner, metrics_logger, env, env_index, rl_module, **kwargs):
        values = episode.get_infos(-1)
        for name, value in values.items():
            if not self._should_log_episode_value(name, value):
                continue
            if name.startswith(AFFORDABILITY_PREFIX):
                metrics_logger.log_value(name, value, reduce="sum")
            else:
                metrics_logger.log_value(name, value, reduce="mean", window=100)

        ride_env = env.envs[env_index].unwrapped
        self._on_episode_end(episode, metrics_logger, ride_env, values)

        stats = ray.get_actor("metrics")
        stats.episode_step.remote(episode.custom_data["last_actions"])

        log_observation_diagnostics(metrics_logger, ride_env)
        config_name = ride_env.config_combo_name
        won_objective = float(values["won_objective"])
        if config_name == "base":
            metrics_logger.log_value("constraint_base_wins", won_objective, reduce="sum")
            metrics_logger.log_value("constraint_base_episodes", 1, reduce="sum")

        for constraint, mode in ride_env.constraint_modes.items():
            if mode is None:
                continue
            metric_prefix = f"{constraint}_constraint_{mode}"
            days_fraction_field = CONSTRAINT_DAYS_FRACTION_FIELDS[constraint]
            metrics_logger.log_value(f"{metric_prefix}_wins", won_objective, reduce="sum")
            metrics_logger.log_value(f"{metric_prefix}_episodes", 1, reduce="sum")
            metrics_logger.log_value(
                f"{metric_prefix}_{days_fraction_field}",
                values[f"{constraint}_constraint_{days_fraction_field}"],
                reduce="mean",
                window=100,
            )
        
        for target in ride_env.target_ranges:
            if target.name not in ride_env.targets:
                continue
            target_value = ride_env.targets[target.name]
            stats.add_stat.remote(ride_env.chosen_park.filename, target.name, target_value, values[target.name])
            metrics_logger.log_value(f"C{config_name}_T{target.name}", values[target.name], reduce="mean", window=100)

            if target.name in ride_env.errors:
                error_values = ride_env.errors
            elif target.name in ride_env.on_win_errors:
                error_values = ride_env.on_win_errors
            else:
                continue

            metrics_logger.log_value(f"{target.name}_error", error_values[target.name], reduce="mean", window=100)
            metrics_logger.log_value(f"C{config_name}_T{target.name}_error", error_values[target.name], reduce="mean", window=100)

    def _on_train_result(self, algorithm, result, env_config, env_runner_results):
        pass

    def on_train_result(self, *, algorithm, metrics_logger, result, **kwargs):
        env_config = algorithm.config.env_config
        env_runner_results = result.get("env_runners", {})
        affordability_diagnostics = summarize_affordability_diagnostics(env_runner_results)
        if affordability_diagnostics:
            result['affordability_diagnostics'] = affordability_diagnostics
        observation_diagnostics = compile_observation_diagnostics(env_runner_results)
        if observation_diagnostics['clipping'] or observation_diagnostics['asinh']:
            result['observation_diagnostics'] = observation_diagnostics
        maximum_target_win_rate = env_config["constraint_target_win_rate"]
        base_win_rate_tolerance = env_config["constraint_base_win_rate_tolerance"]
        target_maximum_increase = env_config["constraint_target_max_increase_per_iteration"]
        recovery_decrease_factor = env_config.get("constraint_recovery_decrease_factor", 1.0)
        recovery_win_rate_margin = env_config.get("constraint_recovery_win_rate_margin", 0.05)
        recovery_min_episodes = env_config.get("constraint_recovery_min_episodes", 32)
        
        assert 1.0 <= recovery_decrease_factor < math.inf
        assert 0.0 < recovery_win_rate_margin < 1.0
        assert type(recovery_min_episodes) is int
        assert recovery_min_episodes > 0
        
        window_size = env_config["constraint_win_rate_window"]
        min_episodes = env_config["constraint_min_episodes"]
        base_batch_wins = env_runner_results.get("constraint_base_wins", 0.0)
        base_batch_episodes = env_runner_results.get("constraint_base_episodes", 0.0)
        base_history, base_rolling_wins, base_rolling_episodes = append_constraint_batch(self.base_win_history, base_batch_wins, base_batch_episodes, window_size)
        self.base_win_history = base_history
        base_win_rate = base_rolling_wins / base_rolling_episodes if base_rolling_episodes > 0 else math.nan
        base_window_ready = base_rolling_episodes >= min_episodes
        adaptive_target = env_config.get("use_adaptive_constraint_target", True)
        target_ready = base_window_ready if adaptive_target else True
        if adaptive_target:
            desired_target_win_rate = min(maximum_target_win_rate, max(0.0, base_win_rate - base_win_rate_tolerance)) if base_window_ready else math.nan
            target_win_rate = min(desired_target_win_rate, self.constraint_target_win_rate + target_maximum_increase) if base_window_ready else math.nan
        else:
            desired_target_win_rate = maximum_target_win_rate
            target_win_rate = maximum_target_win_rate
        if target_ready:
            self.constraint_target_win_rate = target_win_rate
        
        result["constraint_target_state"] = {
            "adaptive_target": adaptive_target,
            "target_ready": target_ready,
            "target_win_rate": target_win_rate,
            "desired_target_win_rate": desired_target_win_rate,
            "maximum_target_win_rate": maximum_target_win_rate,
            "base_win_rate_tolerance": base_win_rate_tolerance,
            "target_maximum_increase": target_maximum_increase,
            "recovery_decrease_factor": recovery_decrease_factor,
            "recovery_win_rate_margin": recovery_win_rate_margin,
            "recovery_min_episodes": recovery_min_episodes,
            "base": {
                "batch_wins": base_batch_wins,
                "batch_episodes": base_batch_episodes,
                "rolling_wins": base_rolling_wins,
                "rolling_episodes": base_rolling_episodes,
                "window_win_rate": base_win_rate,
                "window_ready": base_window_ready,
            },
        }

        for constraint in CONSTRAINT_MODES:
            self._update_constraint_modes(algorithm, result, constraint)

        if env_config.get("use_shared_constraint_multiplier", False):
            self._update_shared_constraint_multiplier(algorithm, result)

        self._on_train_result(algorithm, result, env_config, env_runner_results)

        stats = ray.get_actor("metrics")
        stats.update_sampling.remote()
