# rctrl

import sys

from training import PathRLTraining, RCTEnv, command_line_value
from env_config import env_config
# from gen_envs.llm import LLMActionMaskRCTEnv


environments = {
    "1": RCTEnv,
    # "3": LLMActionMaskRCTEnv,
}


def _environment_key(args):
    args = iter(args)
    for arg in args:
        if arg in ("cluster", "restore", "test_run", "--restore", "--restore-if-available", "--kill-openrct2"):
            continue
        if arg.startswith("--"):
            next(args, None)
        else:
            return arg


env_key = _environment_key(sys.argv[1:])
if __name__ == "__main__" and env_key not in environments:
    raise ValueError("Specify environment 1")

seed_value = command_line_value("--seed")
seed = int(seed_value) if seed_value is not None else None
ablation = command_line_value("--ablation")
run_name = None
if ablation is not None:
    from ablation_experiments_base import resolve_ablation

    env_config, run_name = resolve_ablation(ablation, seed, env_config)
if any(arg in ("restore", "--restore", "--restore-if-available") for arg in sys.argv):
    if ablation is None or seed is None:
        raise ValueError("Restore requires both --ablation and --seed")

env = environments.get(env_key, RCTEnv)
if env_config.get("use_smerl", False):
    if env is not RCTEnv:
        raise ValueError("The SMERL ablation requires environment 1")
    from smerl.rct import SmerlRCTEnv
    from smerl.training import SmerlTraining

    training = SmerlTraining(SmerlRCTEnv, env_config, seed=seed, run_name=run_name)
else:
    training = PathRLTraining(env, env_config, seed=seed, run_name=run_name)
config, alg = training.config, training.alg
env, env_config = training.env, training.env_config
module_class = training.module_class

if __name__ == "__main__":
    training.run()
