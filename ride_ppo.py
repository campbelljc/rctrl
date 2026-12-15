# rctrl

from pathlib import Path

from ray.rllib.algorithms.ppo import PPO

from callbacks import RideCallback
from gen_envs.target_schema import *
from checkpoint_support.checkpoint_env_runner import CheckpointEnvRunner
from checkpoint_support.checkpoint_rng import get_rng_state, set_rng_state
from checkpoint_support.training_resume import finalize_training_configuration

def ride_callback_from_callbacks(callbacks):
    matches = [callback for callback in callbacks if isinstance(callback, RideCallback)]
    assert len(matches) == 1
    return matches[0]

class RidePPO(PPO):
    _checkpoint_runtime_enabled = False
    _restoring_checkpoint = False
    _pending_checkpoint_runtime = None

    def setup(self, config):
        self.config = config.copy(copy_frozen=False)
        self.config.env_runners(env_runner_cls=CheckpointEnvRunner)
        self.config.freeze()
        super().setup(self.config)
        finalize_training_configuration(Path(self.logdir).parent)
        self._checkpoint_runtime_enabled = True

    def _get_checkpoint_runtime(self):
        states = self.env_runner_group.foreach_env_runner(
            lambda runner: runner.get_checkpoint_state(),
        )
        states = [state for state in states if state is not None]
        expected = set(range(1, self.config.num_env_runners + 1)) if self.config.num_env_runners else {0}
        # A local runner with an environment may exist alongside remote runners.
        required = {state["worker_index"] for state in states}
        if not expected.issubset(required) or len(required) != len(states):
            raise RuntimeError("Cannot save a complete checkpoint while training workers are missing")
        return {
            "version": 1,
            "env_runners": {state["worker_index"]: state for state in states},
            "rng": get_rng_state(),
        }

    def _set_checkpoint_runtime(self, state):
        assert state["version"] == 1
        states = state["env_runners"]

        def restore(runner):
            worker_index = runner.worker_index or 0
            if worker_index not in states:
                if runner.env is not None:
                    raise ValueError(f"Checkpoint is missing environment runner {worker_index}")
                return None
            return runner.set_checkpoint_state(states[worker_index])

        restored = self.env_runner_group.foreach_env_runner(restore)
        if {index for index in restored if index is not None} != set(states):
            raise RuntimeError("Could not restore every checkpointed training worker")
        set_rng_state(state["rng"])

    def get_state(self, components=None, *, not_components=None, **kwargs):
        state = super().get_state(components=components, not_components=not_components, **kwargs)
        if components is None:
            callback = ride_callback_from_callbacks(self.callbacks)
            state["constraint_target_state"] = callback.get_constraint_target_state()
            for constraint in CONSTRAINT_MODES:
                state[f"{constraint}_constraint_callback"] = callback.get_constraint_state(constraint)
            if self._checkpoint_runtime_enabled:
                state["pathrl_runtime"] = self._get_checkpoint_runtime()
        return state

    def set_state(self, state):
        super().set_state(state)
        # RLlib also calls set_state for component-only updates such as set_weights.
        if self._restoring_checkpoint or "constraint_target_state" in state or any(
            f"{constraint}_constraint_callback" in state for constraint in CONSTRAINT_MODES
        ):
            env_config = self.config.env_config
            callback = ride_callback_from_callbacks(self.callbacks)
            callback.set_constraint_target_state(state["constraint_target_state"], env_config)
            for constraint in CONSTRAINT_MODES:
                callback.set_constraint_state(constraint, state[f"{constraint}_constraint_callback"], env_config)
                callback.synchronize_constraint_multipliers(self, constraint)
        if self._restoring_checkpoint:
            self._pending_checkpoint_runtime = state["pathrl_runtime"]
        elif "pathrl_runtime" in state:
            self._set_checkpoint_runtime(state["pathrl_runtime"])

    def restore_from_path(self, path, *args, **kwargs):
        self._restoring_checkpoint = True
        self._pending_checkpoint_runtime = None
        try:
            result = super().restore_from_path(path, *args, **kwargs)
        finally:
            self._restoring_checkpoint = False
        runtime = self._pending_checkpoint_runtime
        self._pending_checkpoint_runtime = None
        if runtime is not None:
            # RLlib broadcasts common connector/weight state after set_state().
            # Worker-specific episodes, connectors and RNG must be restored last.
            self._set_checkpoint_runtime(runtime)
        return result
