"""Compare live OpenRCT2 and RCTEnv continuations across process restarts."""

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp")
os.environ.setdefault("RLLIB_TEST_NO_TF_IMPORT", "1")

import numpy as np
from tqdm import tqdm

from bridge import Bridge
from checkpoint_support.checkpoint_rng import get_rng_state, set_rng_state
from env_config import env_config
from checkpoint_support.checkpoint_environment import get_environment_checkpoint, restore_environment_checkpoint
from gen_envs.rct import RCTEnv


def assert_equal(actual, expected, path="result"):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            assert_equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected), path
        for index, (value, wanted) in enumerate(zip(actual, expected)):
            assert_equal(value, wanted, f"{path}[{index}]")
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected, err_msg=path)
    else:
        assert actual == expected, (path, actual, expected)


def start_bridge(port):
    bridge = Bridge(str(port), headless=True)
    try:
        bridge.bind()
        bridge.start()
        bridge.send_action("pause")
    except BaseException:
        bridge.unbind()
        raise
    return bridge


def assert_idle_checkpoint(bridge, snapshot, seconds, label):
    time.sleep(seconds)
    assert_equal(bridge.get_checkpoint_state()["metadata"], snapshot["metadata"], label)


def advance_native(bridge, ticks):
    assert bridge.send_action("begin_step").rstrip(b"\0") == b"ready"
    try:
        result = bridge.send_action(
            "run_sim", num_ticks=ticks, show_guest_thoughts=0,
            collect_path_crowding=1,
        )
        state = json.loads(bridge.send_action("get_state"))
        counts = json.loads(bridge.send_action("get_visit_counts", include_path_crowding=1))
    finally:
        assert bridge.send_action("end_step").rstrip(b"\0") == b"done"
    return result, state, counts, bridge.get_checkpoint_state()["metadata"]


def validate_native(args):
    first = start_bridge(args.port)
    second = None
    try:
        first.send_park(str(args.park), cheats=False, as_scenario=True)
        first.send_action("pause")
        first.send_action("begin_step")
        first.send_action("run_sim", num_ticks=512, show_guest_thoughts=0, collect_path_crowding=1)
        first.send_action("end_step")
        # Leave the visit/crowding accumulators unread at the save boundary.
        snapshot = first.get_checkpoint_state()
        assert_idle_checkpoint(first, snapshot, args.idle_seconds, "save_metadata")
        expected = [
            advance_native(first, args.ticks)
            for _ in tqdm(range(args.steps), desc="Uninterrupted native continuation")
        ]
        first.unbind()
        second = start_bridge(args.port + 10)
        second.set_checkpoint_state(snapshot)
        assert_idle_checkpoint(second, snapshot, args.idle_seconds, "restored_metadata")
        for index, wanted in enumerate(tqdm(expected, desc="Restored native continuation")):
            assert_equal(advance_native(second, args.ticks), wanted, f"native_step[{index}]")
        return {"matched": True, "steps": args.steps, "ticks_per_step": args.ticks, "park_bytes": len(snapshot["park"])}
    finally:
        first.unbind()
        if second is not None:
            second.unbind()


def advance_environment(env, action):
    result = copy.deepcopy(env.step(action))
    return result, env.bridge.get_checkpoint_state()["metadata"]


def validate_environment(args):
    config = dict(
        env_config, headless=True, seed=args.seed, worker_index=2,
        port_offset=args.env_port_offset, baseline=args.baseline,
    )
    first = RCTEnv(config)
    fresh = None
    try:
        first.reset(seed=args.seed + 2)
        action = {name: 0 for name in first.action_space.spaces}
        for _ in tqdm(range(args.warmup), desc="Warm up environment checkpoint"):
            first.step(action)
        snapshot = get_environment_checkpoint(first)
        random_state = get_rng_state()
        assert_idle_checkpoint(first.bridge, snapshot["simulator"], args.idle_seconds, "source_environment_idle")
        expected = [
            advance_environment(first, action)
            for _ in tqdm(range(args.steps), desc="Uninterrupted environment continuation")
        ]
        continuation_state = first.cur_episode, first.cur_step, first.rng.getstate()
        expected_reset = copy.deepcopy(first.reset())
        expected_next_episode = [
            advance_environment(first, action)
            for _ in tqdm(range(args.steps), desc="Uninterrupted next episode")
        ]
        first.close()
        fresh = RCTEnv(dict(config, port_offset=args.env_port_offset + 500))
        restored = restore_environment_checkpoint(fresh, snapshot)
        assert_idle_checkpoint(
            restored.bridge, snapshot["simulator"], args.idle_seconds, "restored_environment_metadata",
        )
        # The EnvRunner restores process RNGs after rebuilding the environment.
        set_rng_state(random_state)
        for index, wanted in enumerate(tqdm(expected, desc="Restored environment continuation")):
            assert_equal(advance_environment(restored, action), wanted, f"environment_step[{index}]")
        assert continuation_state == (restored.cur_episode, restored.cur_step, restored.rng.getstate())
        assert_equal(restored.reset(), expected_reset, "next_reset")
        for index, wanted in enumerate(tqdm(expected_next_episode, desc="Restored next episode")):
            assert_equal(advance_environment(restored, action), wanted, f"next_episode_step[{index}]")
        assert first.cur_episode == restored.cur_episode
        assert first.cur_step == restored.cur_step
        assert first.rng.getstate() == restored.rng.getstate()
        return {
            "matched": True, "steps": args.steps,
            "baseline": args.baseline,
            "next_episode_steps": args.steps,
            "environment_bytes": len(snapshot["environment"]),
            "park_bytes": len(snapshot["simulator"]["park"]),
        }
    finally:
        first.close()
        if fresh is not None:
            fresh.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "native", "environment"), default="all")
    parser.add_argument("--park", type=Path, default=ROOT / "saved_parks/Barony Bridge (train)_rl.park")
    parser.add_argument("--port", type=int, default=27440)
    parser.add_argument("--env-port-offset", type=int, default=32000)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--ticks", type=int, default=2048)
    parser.add_argument("--baseline", action="store_true", help="Exercise baseline building, staffing, and marketing actions.")
    parser.add_argument("--idle-seconds", type=float, default=0.25, help="Check simulator state stays frozen while idle.")
    parser.add_argument("--output", type=Path, default=Path("/tmp/pathrl_checkpoint_validation.json"))
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.ticks) <= 0:
        parser.error("steps, warmup, and ticks must be positive")
    if not 0 <= args.idle_seconds <= 60:
        parser.error("idle-seconds must be between 0 and 60")
    if args.mode in ("all", "native") and not args.park.is_file():
        parser.error(f"Park file does not exist: {args.park}")
    results = {}
    if args.mode in ("all", "native"):
        results["native"] = validate_native(args)
    if args.mode in ("all", "environment"):
        results["environment"] = validate_environment(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print(f"Saved validation results to {args.output}")


if __name__ == "__main__":
    main()
