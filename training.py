# rctrl

import os
os.environ["PYTHONWARNINGS"] = "ignore::DeprecationWarning"
os.environ["RLLIB_TEST_NO_TF_IMPORT"] = "1"
#os.environ["RAY_record_ref_creation_sites"] = "1"
os.environ["RAY_DEDUP_LOGS"] = "1"
os.environ["RAY_DEDUP_LOGS_SKIP_REGEX"] = (
    r"Not importing TensorFlow(?: Probability)? for test purposes|"
    r"DeprecationWarning: `RLModule\(config=\[RLModuleConfig object\]\)`|"
    r"Actor with class name: 'SingleAgentEnvRunner'.*"
    r"constructor arguments in the object store|"
    r"You are running PPO on the new API stack|"
    r"precision lowered by casting to float32, current"
)
os.environ["RAY_local_fs_capacity_threshold"]="1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from paths import configure_tune_logging
configure_tune_logging()

from gen_envs.helpers import suppress_ray_warnings
suppress_ray_warnings()

import sys
import random
from collections import defaultdict

import ray
import torch
import numpy as np
from ray import tune
import matplotlib.pyplot as plt
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from tqdm import tqdm

from paths import BASE_DIR, RAY_RESULTS_DIR
from env_config import NUM_GPUS, NUM_ROLLOUT_WORKERS
from gen_envs.rct import RCTEnv
from gen_envs.consts import MODES, MODE_ACTIONS, mode_to_str
from ride_ppo import RidePPO
from callbacks import RideCallback
from ride_learner import RidePPOTorchLearner
from ride_rl_module import RideTorchRLModule
from ride_observations import make_ride_observation_connector
from checkpoint_support.training_resume import save_training_configuration, load_training_configuration
from training_defaults import TRAINING_DEFAULTS


def command_line_value(flag, default=None):
    if flag not in sys.argv:
        return default
    flag_index = sys.argv.index(flag)
    if flag_index + 1 >= len(sys.argv):
        raise ValueError(f"Expected a value after {flag}")
    return sys.argv[flag_index + 1]


_fig_ride_types, _ax_ride_types, _bars_ride_types = None, None, None
_fig_modes, _ax_modes, _bars_modes = None, None, None
@ray.remote(name='metrics')
class RLStats:
    def __init__(self):
        self.vals_by_park = {}
        self.goals_by_park = {}

        self.ct = 0

        # build labels
        self.ride_types = RCTEnv.ride_types
        self.labels   = [
            f"{rd.name}" # ({rd.shop_name})"
            for rd in self.ride_types
        ]
        self.action_counts = {label: 0 for label in self.labels}
        self.avg_prices = {label: 0 for label in self.labels}
        self.mode_labels = [*MODES, "no-op"]
        self.mode_counts = {label: 0 for label in self.mode_labels}

        # create the fig and axes
        global _fig_ride_types, _ax_ride_types, _bars_ride_types
        if _fig_ride_types is None:
            plt.ion()
            _fig_ride_types, _ax_ride_types = plt.subplots(figsize=(10,5))
            _ax_ride_types.set_title("Action Counts")
            _ax_ride_types.set_ylim(0, 10)
            _ax_ride_types.grid(True)
            _bars_ride_types = _ax_ride_types.bar(range(len(self.labels)),
                            [0]*len(self.labels))
            _ax_ride_types.set_xticks(range(len(self.labels)))
            _ax_ride_types.set_xticklabels(self.labels, rotation=90)
            _fig_ride_types.tight_layout()
            _fig_ride_types.show()

        global _fig_modes, _ax_modes, _bars_modes
        if _fig_modes is None:
            _fig_modes, _ax_modes = plt.subplots(figsize=(10,5))
            _ax_modes.set_title("Action Modes")
            _ax_modes.set_ylim(0, 10)
            _ax_modes.grid(True)
            _bars_modes = _ax_modes.bar(range(len(self.mode_counts)),
                            [0]*len(self.mode_counts))
            _ax_modes.set_xticks(range(len(self.mode_counts)))
            _ax_modes.set_xticklabels(list(self.mode_counts.keys()), rotation=90)
            _fig_modes.tight_layout()
            _fig_modes.show()

    def episode_step(self, last_actions):
        built = False
        for last_action in last_actions:
            if "mode" in last_action:
                if last_action["mode"] == "no-op":
                    mode_name = "no-op"
                else:
                    mode_name = mode_to_str(int(last_action["mode"]))
                assert mode_name != "unknown"
                selected_modes = [mode_name]
            else:
                selected_modes = [
                    mode_name
                    for mode_name in MODES
                    if int(last_action[f"{mode_name}_action"])
                    == MODE_ACTIONS["apply"]
                ]
                if not selected_modes:
                    selected_modes.append("no-op")

            if 'build' in selected_modes:
                ride = self.ride_types[last_action['type']]
                label = f"{ride.name}" # ({last_action[1]})"
                built = True
                self.action_counts[label] += 1
                self.avg_prices[label] += last_action['price']
            for mode_name in selected_modes:
                self.mode_counts[mode_name] += 1

        if built:
            global _fig_ride_types, _ax_ride_types, _bars_ride_types

            # update bar heights
            for bar, lbl in zip(_bars_ride_types, self.labels):
                bar.set_height(self.action_counts[lbl])

            for txt in list(_ax_ride_types.texts):
                txt.remove()
            avg_price_labels = [
                f"{(self.avg_prices[lbl] / max(1, self.action_counts[lbl])):.2f}"
                for lbl in self.labels
            ]
            _ax_ride_types.bar_label(_bars_ride_types, labels=avg_price_labels, padding=3, fmt="(%s)", fontsize=8)

            # update y-limit
            max_height = max(self.action_counts.values())
            if max_height > 10:
                _ax_ride_types.set_ylim(0, max_height + 10)
            else:
                _ax_ride_types.set_ylim(0, 100)

            _fig_ride_types.canvas.draw()
            _fig_ride_types.canvas.flush_events()

        global _fig_modes, _ax_modes, _bars_modes
        # update bar heights
        for bar, lbl in zip(_bars_modes, self.mode_labels):
            bar.set_height(self.mode_counts[lbl])
        # update y-limit
        max_height = max(self.mode_counts.values())
        if max_height > 10:
            _ax_modes.set_ylim(0, max_height + 10)
        else:
            _ax_modes.set_ylim(0, 100)
        _fig_modes.canvas.draw()
        _fig_modes.canvas.flush_events()

    def add_stat(self, park_filename, target, goal, actual):
        park_filename = park_filename.split('/')[-1]
        if park_filename not in self.vals_by_park:
            self.vals_by_park[park_filename] = defaultdict(list)
            self.goals_by_park[park_filename] = defaultdict(list)
        self.vals_by_park[park_filename][target].append(actual)
        self.goals_by_park[park_filename][target].append(goal)

    def update_sampling(self):
        self.action_counts = {label: 0 for label in self.labels}
        self.avg_prices = {label: 0 for label in self.labels}
        self.mode_counts = {label: 0 for label in self.mode_labels}


class PathRLTraining:
    alg = RidePPO
    callback_class = RideCallback
    module_class = RideTorchRLModule
    learner_class = RidePPOTorchLearner
    episodes_to_numpy = False
    env_to_module_connector = staticmethod(make_ride_observation_connector)
    map_size = None
    park_filename = None
    batch_mode = "truncate_episodes"
    save_training_configuration = staticmethod(save_training_configuration)
    load_training_configuration = staticmethod(load_training_configuration)

    def __init__(self, env, env_config, *, seed=None, run_name=None):
        self.env = env
        self.env_config = env_config = dict(env_config)
        self.run_name = run_name
        if self.park_filename is not None:
            env_config["park_filename"] = self.park_filename

        self.seed = seed
        if seed is not None:
            assert seed >= 0, "--seed must be non-negative"
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True, warn_only=True)
            env_config["seed"] = seed
            print(f"Experiment seed: {seed}")
        self.model_config = self.build_model_config()
        self.num_gpus_per_learner = float(command_line_value("--num-gpus-per-learner", str(NUM_GPUS)))
        self.config = self.build_config()

    def build_model_config(self):
        return {
            "map_size": self.map_size or self.env_config["minimal_map_size"],
            "seed": self.seed,
            **{key: self.env_config[key] for key in TRAINING_DEFAULTS},
        }

    def ppo_defaults(self):
        settings = self.env_config
        schedule_timesteps = int(settings["ppo_schedule_timesteps"])
        return {
            "gamma": settings["ppo_gamma"],
            "lambda_": settings["gae_lambda"],
            "clip_param": 0.2,
            "entropy_coeff": [[0, 0.01], [0.75 * schedule_timesteps, 0.0025]],
            "kl_coeff": 0.2,
            "kl_target": 0.02,
            "lr": [[0, 5e-4], [schedule_timesteps, 1e-5]],
            "grad_clip": 40.0,
            "vf_clip_param": 20.0,
            "vf_loss_coeff": 1.5,
            "num_epochs": 12,
            "minibatch_size": settings["ppo_minibatch_size"],
            "train_batch_size_per_learner": settings["ppo_train_batch_size_per_learner"],
            "rollout_fragment_length": settings["ppo_rollout_fragment_length"],
        }

    def build_config(self):
        ppo = self.ppo_defaults()
        for key in ("train_batch_size_per_learner", "minibatch_size", "num_epochs"):
            ppo[key] = int(command_line_value("--" + key.replace("_", "-"), ppo[key]))
        assert ppo["minibatch_size"] <= ppo["train_batch_size_per_learner"], "--minibatch-size must not exceed --train-batch-size-per-learner"
        fragment = command_line_value("--rollout-fragment-length", ppo.pop("rollout_fragment_length"))
        return (
            PPOConfig()
            .training(**ppo)
            .api_stack(enable_rl_module_and_learner=True, enable_env_runner_and_connector_v2=True)
            .environment(self.env, env_config=self.env_config, disable_env_checking=True, normalize_actions=False)
            .env_runners(
                num_env_runners=int(command_line_value("--num-env-runners", NUM_ROLLOUT_WORKERS)),
                num_cpus_per_env_runner=0.5,
                rollout_fragment_length="auto" if fragment == "auto" else int(fragment),
                sample_timeout_s=300,
                batch_mode=self.batch_mode,
                episodes_to_numpy=self.episodes_to_numpy,
                env_to_module_connector=self.env_to_module_connector,
            )
            .callbacks(self.callback_class)
            .framework("torch")
            .debugging(seed=self.seed)
            .rl_module(rl_module_spec=RLModuleSpec(module_class=self.module_class, model_config=self.model_config))
            .learners(num_learners=0, num_gpus_per_learner=self.num_gpus_per_learner, learner_class=self.learner_class)
        )

    def sample_test_action(self, env):
        assert np.sum(env.valid_actions) > 0
        position = np.random.choice(range(env.num_actions), p=env.valid_actions / np.sum(env.valid_actions))
        ride_type = next(i for i, ride in enumerate(env.ride_types) if ride.name == "RIDE_TYPE_ROTO_DROP")
        return {
            'mode': 0, 'position': position, 'type': ride_type,
            'price': [random.random()], 'queue_line_length': [0.2],
        }

    def test_run(self):
        env = self.env(self.env_config)
        try:
            for i in tqdm(range(5), desc="Testing training episodes"):
                random.seed(i)
                print(i, end=' - ')
                obs, _ = env.reset()
                episode_reward = 0
                done, trunc = False, False
                with tqdm(desc="Testing episode steps", unit="step", leave=False) as progress:
                    while not (done or trunc):
                        obs, reward, done, trunc, info = env.step(self.sample_test_action(env))
                        episode_reward += reward
                        progress.update()
                        input()
                    steps = progress.n
                input("done ep")
                vals = "_".join([f"{k}{round(v, 2)}_" for k, v in reversed(list(env.values.items()))])
                print(f"Done episode. Reward: {round(episode_reward, 2)}. Num steps: {steps}; path positions: {len(env.path_positions)}; vals: {vals[:-1]}")
        finally:
            env.close()

    def run(self):
        if 'cluster' in sys.argv:
            ray.init(address="auto", runtime_env={"working_dir": BASE_DIR})
        if not ray.is_initialized():
            ray_num_cpus = int(command_line_value("--ray-num-cpus", os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
            object_store_memory_gb = float(command_line_value("--object-store-memory-gb", 2 if sys.platform == "darwin" else 4))
            ray_init_options = {
                "num_cpus": ray_num_cpus, "num_gpus": self.num_gpus_per_learner,
                "object_store_memory": int(object_store_memory_gb * 1024 ** 3),
                "include_dashboard": False,
            }
            if "RAY_TMPDIR" in os.environ:
                ray_init_options["_temp_dir"] = os.environ["RAY_TMPDIR"]
            ray.init(**ray_init_options)
            print(f"Ray resources: {ray.cluster_resources()}")
        try:
            metric_stats = RLStats.remote()
            self.run_experiment()
        finally:
            ray.shutdown()

    def run_experiment(self):
        stop_timesteps = int(command_line_value("--stop-timesteps", "1200000"))
        if "--kill-openrct2" in sys.argv:
            os.system("pkill -9 OpenRCT2")

        stop = {
            "training_iteration": 60000,
            "num_env_steps_sampled_lifetime": stop_timesteps,
        }
        restore_requested = any(arg in ("restore", "--restore") for arg in sys.argv)
        restore_if_available = "--restore-if-available" in sys.argv
        test_run_requested = "test_run" in sys.argv
        run_folder = os.path.join(RAY_RESULTS_DIR, self.run_name) if self.run_name is not None else None
        should_restore = False
        if restore_requested or restore_if_available:
            if run_folder is None:
                raise ValueError("Restore requires a named run")
            if tune.Tuner.can_restore(run_folder):
                should_restore = True
            elif restore_requested or os.path.exists(run_folder):
                raise ValueError(f"No restorable Tune experiment found at {run_folder}")

        if not should_restore and not test_run_requested:
            training_config = self.config.to_dict()
            tuner = tune.Tuner(
                self.alg,
                param_space=training_config,
                run_config=tune.RunConfig(
                    name=self.run_name,
                    stop=stop, verbose=2,
                    storage_path=RAY_RESULTS_DIR,
                    checkpoint_config=tune.CheckpointConfig(checkpoint_frequency=5, checkpoint_at_end=True)
                ),
                tune_config = tune.TuneConfig(reuse_actors=True)
            )
            if run_folder is not None:
                self.save_training_configuration(run_folder, training_config)
            results = tuner.fit()
            if results.errors:
                raise RuntimeError(f"Tune reported {len(results.errors)} failed trial(s)")
        elif test_run_requested:
            self.test_run()
        else:
            assert run_folder is not None
            restored_config = self.load_training_configuration(run_folder)
            print("Restoring from folder:", run_folder)
            restored = tune.Tuner.restore(
                path=run_folder,
                trainable=self.alg,                     # same as your original `alg`
                param_space=restored_config,
                resume_unfinished=True,            # continue incomplete trials
                resume_errored=True                # reload from last ckpt of errored trials
            )

            # Now continue fitting:
            results = restored.fit()
            if results.errors:
                raise RuntimeError(f"Tune reported {len(results.errors)} failed trial(s)")
