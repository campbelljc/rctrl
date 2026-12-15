## rctrl

import os
import math
import logging
import warnings
import subprocess
from glob import glob
from functools import lru_cache

import numpy as np

from paths import PARK_DIR, DEFAULT_PARK


PORTS_PER_WORKER = 16
PORTS_PER_VECTOR_ENV = 8
PORT_PAIR_ATTEMPTS = 4
PORT_PAIR_STRIDE = 2
MAX_PORT_OFFSET = 59_392


def openrct2_port_candidates(port_offset, port_worker_index=None, vector_index=0):
    assert 0 <= port_offset <= MAX_PORT_OFFSET
    assert 0 <= vector_index < PORTS_PER_WORKER // PORTS_PER_VECTOR_ENV
    if port_worker_index is None:
        first_port = 5550 + port_offset
    else:
        assert port_worker_index >= 0
        first_port = (
            5555
            + port_offset
            + port_worker_index * PORTS_PER_WORKER
            + vector_index * PORTS_PER_VECTOR_ENV
        )
    starting_ports = tuple(
        str(first_port + attempt * PORT_PAIR_STRIDE)
        for attempt in range(PORT_PAIR_ATTEMPTS)
    )
    assert int(starting_ports[-1]) + 1 <= 65535
    return starting_ports


def centermost_coord(coordinates):
    assert len(coordinates) > 0
    mean_x = sum(x for x, y in coordinates) / len(coordinates)
    mean_y = sum(y for x, y in coordinates) / len(coordinates)

    def distance(coord, mean_coord):
        return math.sqrt((coord[0] - mean_coord[0]) ** 2 + (coord[1] - mean_coord[1]) ** 2)

    mean_coord = (mean_x, mean_y)
    centermost_coord = min(coordinates, key=lambda coord: distance(coord, mean_coord))
    return centermost_coord

class _SuppressRayNoise(logging.Filter):
    def filter(self, record):
        return not record.getMessage().startswith(
            (
                "Not importing TensorFlow",
                "DeprecationWarning: `RLModule(config=[RLModuleConfig object])`",
                "You are running PPO on the new API stack!",
            )
        )

def suppress_ray_warnings():
    worker_warning_filter = "ignore::FutureWarning:ray._private.worker"
    python_warning_filters = os.environ.get("PYTHONWARNINGS", "").split(",")
    if worker_warning_filter not in python_warning_filters:
        python_warning_filters.append(worker_warning_filter)
    os.environ["PYTHONWARNINGS"] = ",".join(warning_filter for warning_filter in python_warning_filters if warning_filter)
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"ray\._private\.worker")

    ray_noise_filter = _SuppressRayNoise()
    for logger_name in (
        "ray.rllib.utils.framework",
        "ray.rllib",
        "ray._common.deprecation",
        "ray.rllib.algorithms.algorithm_config",
    ):
        logging.getLogger(logger_name).addFilter(ray_noise_filter)

warnings.filterwarnings("ignore", message=r".*Box (?:low|high)'s precision lowered by casting to float32, " r"current (?:low|high)\.dtype=float64", category=UserWarning, module=r"gymnasium\.spaces\.box")
warnings.filterwarnings("ignore", message=r".*The obs returned by the `reset\(\)` method.*", category=UserWarning, module=r"gymnasium\.utils\.passive_env_checker")

def prettify_ride_name(ride_name):
    return ride_name.replace("RIDE_TYPE_", "").replace('_', ' ').title()

def get_parks(config):
    park_filenames = []
    dataset = config.get('use_dataset', None)
    if config.get('use_park_dataset', False):
        for park_filename in sum([ glob(PARK_DIR+"/"+x) for x in ("*.park","*.sc6","*.sc4") ], []):
            park_filenames.append(park_filename)
    elif dataset is not None:
        for park_filename in sum([ glob(f"{dataset}/*."+x) for x in ("park","sc6","sc4", "SC6") ], []):
            park_filenames.append(park_filename)
        if len(park_filenames) == 0:
            raise ValueError(f"No parks found in dataset: {dataset}")
    elif 'park_filename' in config:
        park_filenames.append(config['park_filename'])
    else:
        park_filenames.append(DEFAULT_PARK)
    #print("Parks:", park_filenames)
    return park_filenames

def close(y, x, atol=5e-4):
    return abs(y - x) <= atol
    #return np.isclose(y, x, rtol=0, atol=5e-4)

def alert(sound="Glass", blocking=False):
    path = f"/System/Library/Sounds/{sound}.aiff"
    cmd = ["afplay", path]
    if blocking:
        subprocess.run(cmd, check=False)
    else:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

@lru_cache(maxsize=256)  # tune this if you have many unique shapes
def _bilinear_grid(A: int, B: int, y: int, x: int):
    """
    Precompute indices and weights for bilinear resize from (A,B) -> (y,x).
    Cached because it depends only on sizes, not data.
    Returns:
      y0 (y,), y1 (y,), wy (y,) float32
      x0 (x,), x1 (x,), wx (x,) float32
    """
    # Sample positions in source coordinates (include endpoints)
    ys = np.linspace(0, A - 1, y, dtype=np.float32)
    xs = np.linspace(0, B - 1, x, dtype=np.float32)

    y0 = ys.astype(np.int64)
    x0 = xs.astype(np.int64)
    y1 = np.minimum(y0 + 1, A - 1)
    x1 = np.minimum(x0 + 1, B - 1)

    wy = (ys - y0).astype(np.float32)
    wx = (xs - x0).astype(np.float32)

    return y0, y1, wy, x0, x1, wx

def resize_bilinear_np_keep_last(M: np.ndarray, y: int, x: int) -> np.ndarray:
    """
    Bilinear resize over spatial dims only, with cached grids.
    Input:  (A,B) or (A,B,C)
    Output: (y,x) or (y,x,C)
    """
    M = np.asarray(M)
    squeeze = False
    if M.ndim == 2:
        M = M[..., None]
        squeeze = True
    elif M.ndim != 3:
        raise ValueError("M must be 2D or 3D (A,B[,C]).")

    # Work in float32 for speed/bandwidth
    if M.dtype != np.float32:
        M = M.astype(np.float32, copy=False)

    A, B, C = M.shape

    # Fast path: same size
    if A == y and B == x:
        return M[..., 0] if squeeze else M

    y0, y1, wy, x0, x1, wx = _bilinear_grid(A, B, y, x)

    # Broadcast weights to (y, x, 1) without allocating huge intermediates
    wy = wy[:, None, None]
    wx = wx[None, :, None]

    # Gather corners (each is (y, x, C))
    Ia = M[y0[:, None], x0[None, :]]
    Ib = M[y1[:, None], x0[None, :]]
    Ic = M[y0[:, None], x1[None, :]]
    Id = M[y1[:, None], x1[None, :]]

    out = (Ia * (1 - wy) * (1 - wx) +
           Ib * (wy)     * (1 - wx) +
           Ic * (1 - wy) * (wx) +
           Id * (wy)     * (wx))

    return out[..., 0] if squeeze else out
