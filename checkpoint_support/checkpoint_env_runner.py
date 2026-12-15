# rctrl

from copy import deepcopy
import sys

import gymnasium as gym
from ray.rllib.core import COMPONENT_RL_MODULE
from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner
from gymnasium.wrappers import Autoreset, OrderEnforcing, PassiveEnvChecker, TimeLimit

from gen_envs.rct import RCTEnv
from paths import SlurmTqdm as tqdm
from checkpoint_support.checkpoint_rng import get_rng_state, set_rng_state
from checkpoint_support.checkpoint_environment import get_environment_checkpoint, restore_environment_checkpoint

# RLlib configurations can contain a pickled reference to the original runner module.
sys.modules.setdefault("checkpoint_env_runner", sys.modules[__name__])


def wrapped_env_state(env):
    if isinstance(env, TimeLimit):
        return ("time_limit", env._elapsed_steps, wrapped_env_state(env.env))
    if isinstance(env, OrderEnforcing):
        return ("order", env._has_reset, wrapped_env_state(env.env))
    if isinstance(env, PassiveEnvChecker):
        return ("checker", (env.checked_reset, env.checked_step, env.checked_render), wrapped_env_state(env.env))
    if isinstance(env, Autoreset):
        return ("autoreset", env.autoreset, wrapped_env_state(env.env))
    if isinstance(env, gym.Wrapper):
        raise TypeError(f"Checkpointing does not support environment wrapper {type(env).__name__}")
    if isinstance(env, RCTEnv):
        return ("environment", get_environment_checkpoint(env))
    return ("environment", env.get_checkpoint_state())


def restore_wrapped_env(env, state):
    kind = state[0]
    if kind == "environment":
        assert not isinstance(env, gym.Wrapper)
        if isinstance(env, RCTEnv):
            return restore_environment_checkpoint(env, state[1])
        return env.set_checkpoint_state(state[1])
    if kind == "time_limit":
        assert isinstance(env, TimeLimit)
        env._elapsed_steps = state[1]
    elif kind == "order":
        assert isinstance(env, OrderEnforcing)
        env._has_reset = state[1]
    elif kind == "checker":
        assert isinstance(env, PassiveEnvChecker)
        env.checked_reset, env.checked_step, env.checked_render = state[1]
    elif kind == "autoreset":
        assert isinstance(env, Autoreset)
        env.autoreset = state[1]
    else:
        raise ValueError(f"Unknown checkpoint environment wrapper {kind}")
    env.env = restore_wrapped_env(env.env, state[2])
    return env


class CheckpointEnvRunner(SingleAgentEnvRunner):
    """Keep worker-specific rollout state separate from RLlib's weight broadcasts."""

    def get_checkpoint_state(self):
        if self.env is None:
            return None
        vector_env = self.env.unwrapped
        assert isinstance(vector_env, gym.vector.SyncVectorEnv)
        # Snapshot before any serialization or simulator I/O can affect a generator.
        rng_state = get_rng_state()
        state = {
            "version": 1,
            "worker_index": self.worker_index or 0,
            "num_envs": self.num_envs,
            "runner": super().get_state(not_components=[COMPONENT_RL_MODULE]),
            "weights_seq_no": self._weights_seq_no,
            "needs_initial_reset": self._needs_initial_reset,
            "ongoing_episodes": self._ongoing_episodes,
            "done_episodes_for_metrics": self._done_episodes_for_metrics,
            "ongoing_episodes_for_metrics": self._ongoing_episodes_for_metrics,
            "cached_to_module": self._cached_to_module,
            "shared_data": self._shared_data,
            "metrics": self.metrics.get_state(),
            "callbacks": self._callbacks,
            "vector": {
                "env_obs": vector_env._env_obs,
                "observations": vector_env._observations,
                "rewards": vector_env._rewards,
                "terminations": vector_env._terminations,
                "truncations": vector_env._truncations,
                "autoreset_envs": vector_env._autoreset_envs,
                "action_space": vector_env.action_space,
                "observation_space": vector_env.observation_space,
                "autoreset_mode": vector_env.autoreset_mode,
            },
            "rng": rng_state,
        }
        state = deepcopy(state)
        try:
            state["environments"] = [
                wrapped_env_state(env)
                for env in tqdm(vector_env.envs, desc="Saving active parks", delay=10)
            ]
        finally:
            set_rng_state(rng_state)
        return state

    def set_checkpoint_state(self, state):
        assert state["version"] == 1
        assert state["worker_index"] == (self.worker_index or 0)
        assert state["num_envs"] == self.num_envs
        vector_env = self.env.unwrapped
        assert isinstance(vector_env, gym.vector.SyncVectorEnv)
        assert state["vector"]["autoreset_mode"] == vector_env.autoreset_mode
        assert len(state["environments"]) == len(vector_env.envs)
        state = deepcopy(state)
        for index, env_state in enumerate(tqdm(state["environments"], desc="Restoring active parks", delay=10)):
            vector_env.envs[index] = restore_wrapped_env(vector_env.envs[index], env_state)
        vector_env._env_obs = state["vector"]["env_obs"]
        vector_env._observations = state["vector"]["observations"]
        vector_env._rewards = state["vector"]["rewards"]
        vector_env._terminations = state["vector"]["terminations"]
        vector_env._truncations = state["vector"]["truncations"]
        vector_env._autoreset_envs = state["vector"]["autoreset_envs"]
        vector_env.action_space = state["vector"]["action_space"]
        vector_env.observation_space = state["vector"]["observation_space"]
        vector_env.single_action_space = vector_env.envs[0].action_space
        vector_env.single_observation_space = vector_env.envs[0].observation_space
        super().set_state(state["runner"])
        self._weights_seq_no = state["weights_seq_no"]
        self._needs_initial_reset = state["needs_initial_reset"]
        self._ongoing_episodes = state["ongoing_episodes"]
        self._done_episodes_for_metrics = state["done_episodes_for_metrics"]
        self._ongoing_episodes_for_metrics = state["ongoing_episodes_for_metrics"]
        self._cached_to_module = state["cached_to_module"]
        self._shared_data = state["shared_data"]
        self.metrics.set_state(state["metrics"])
        self._callbacks = state["callbacks"]
        # Wall-clock sampling duration is intentionally restarted on the new process.
        self._time_after_sampling = None
        set_rng_state(state["rng"])
        return self.worker_index or 0
