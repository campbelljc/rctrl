# rctrl

import os
import sys
import platform

from training_defaults import TRAINING_DEFAULTS

if 'pathrl_results.py' in sys.argv:
    print("GEN")
    NUM_GPUS = 0
    NUM_ROLLOUT_WORKERS = 0
elif 'macOS' in platform.platform() and 'cluster' not in sys.argv:
    NUM_GPUS = 0
    NUM_ROLLOUT_WORKERS = 10
else:
    #print("Using GPU")
    NUM_GPUS = 1
    NUM_ROLLOUT_WORKERS = 15

env_config = {
    'minimal_map_size': (51, 51),
    "random_invalid_rides": True,
    "random_objective": True,
    "headless": True,
    "verbose": False,
    "baseline": False,
    "baseline_random": False,
    "use_cheats": False,
    **TRAINING_DEFAULTS,
    "port_offset": int(os.environ.get("PATHRL_PORT_OFFSET", "0")),
    'park_filename': 'Barony Bridge (train).park',
}
