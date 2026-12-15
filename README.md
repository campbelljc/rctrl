# rctrl

Train a PPO agent for gameplay in OpenRCT2.

## Installing requirements and setting up environment

1. Install the original RollerCoaster Tycoon 2 game data.
2. Build libzmq 4.3.5 with `--enable-drafts` as described in the [PyZMQ draft socket guide](https://pyzmq.readthedocs.io/en/latest/howto/draft.html). CMake files expect the library to be found in `/usr/local/lib/libzmq.a`.
3. Build [our modified versiom of OpenRCT2](https://github.com/campbelljc/OpenRCT2/blob/final_changes/readme.md#3-building-the-game).
4. Install the required version of Python and various libraries by running the following:
```
ZMQ_PREFIX=/usr/local ZMQ_DRAFT_API=1 conda env create -f requirements.yml
conda activate ray256
python -c 'import zmq; assert zmq.DRAFT_API and zmq.has("draft"), "ZeroMQ draft support is missing"'
export PATHRL_RCT_EXECUTABLE="/path/to/OpenRCT2/build/OpenRCT2.app/Contents/MacOS/OpenRCT2"
export RAY_RESULTS_DIR="$HOME/ray_results"
export RAY_TMPDIR="$(mktemp -d /tmp/rctrl.XXXXXX)"
```
5. Download the [track dataset](https://github.com/campbelljc/trackrl/blob/main/DATASET.md) and place files in a `tracks/` subdirectory.

## Training a model


```
python pathrl.py 1
```

Use `--num-gpus-per-learner 0` for CPU training and `--num-env-runners 2` to run two simulator workers.