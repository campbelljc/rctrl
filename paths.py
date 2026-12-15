# rctrl

import os
import platform

from tqdm import tqdm as _tqdm

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
USER_HOME = os.path.expanduser("~")
PARK_DIR = os.path.join(PROJECT_DIR, "small_parks")
DEFAULT_PARK = os.path.join(PROJECT_DIR, "Barony Bridge (train).park")
V1_VERSION = "v1_9"
V1_TRAINING_PARK_FILENAME = "1-Barony Bridge (with path).park"

if 'macOS' in platform.platform():
    default_rct_executable = "/Users/jcampbell/Projects/Apps/openrct2-pathrl/build/OpenRCT2.app/Contents/MacOS/OpenRCT2"
    RAY_RESULTS_DIR = "/Users/jcampbell/ray_results/"
elif 'cloud' in platform.platform():
    default_rct_executable = os.path.join(USER_HOME, "OpenRCT2", "build", "openrct2")
    RAY_RESULTS_DIR = os.path.join(USER_HOME, "ray_results")
else:
    default_rct_executable = os.path.join(USER_HOME, "openrct2-pathrl", "install-nibi", "bin", "openrct2-cli")
    RAY_RESULTS_DIR = os.environ.get("RAY_RESULTS_DIR", os.path.expanduser("~/scratch/ray_results"))

RCT_EXECUTABLE = os.environ.get("PATHRL_RCT_EXECUTABLE", default_rct_executable)
PARK_PATH = f"{PROJECT_DIR}{os.sep}"
BASE_DIR = PARK_PATH
RAY_RESULTS_DIR = os.environ.get("RAY_RESULTS_DIR", RAY_RESULTS_DIR)

def is_nibi(allow_slurm_fallback=True):
    if allow_slurm_fallback and os.environ.get("SLURM_JOB_ID"):
        return True
    cluster_markers = (os.environ.get("CC_CLUSTER", ""), os.environ.get("SLURM_CLUSTER_NAME", ""), os.environ.get("HOSTNAME", ""), platform.node())
    return any("nibi" in marker.casefold() for marker in cluster_markers)


class SlurmTqdm(_tqdm):
    """Keep interactive progress bars out of Slurm job logs."""

    def __init__(self, *args, **kwargs):
        if os.environ.get("SLURM_JOB_ID"):
            kwargs["disable"] = True
        super().__init__(*args, **kwargs)


def configure_tune_logging():
    if not is_nibi(allow_slurm_fallback=False):
        return

    # Environment callbacks apply to both new and restored Tune experiments.
    os.environ["TUNE_DISABLE_AUTO_CALLBACK_LOGGERS"] = "1"
    callbacks = [callback.strip() for callback in os.environ.get("RAY_TUNE_CALLBACKS", "").split(",") if callback.strip()]
    for callback in ("ray.tune.logger.CSVLoggerCallback", "ray.tune.logger.JsonLoggerCallback"):
        if callback not in callbacks:
            callbacks.append(callback)
    os.environ["RAY_TUNE_CALLBACKS"] = ",".join(callbacks)
