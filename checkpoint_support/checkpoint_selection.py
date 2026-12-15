# rctrl

"""Lightweight RLlib checkpoint selection from Tune result logs."""

import io
import json
import math
import pickletools
from pathlib import Path

from paths import SlurmTqdm as tqdm


def _checkpoint_number(checkpoint_path):
    name = checkpoint_path.name
    if not name.startswith("checkpoint_"):
        return -1
    suffix = name[len("checkpoint_"):]
    return int(suffix) if suffix.isdigit() else -1


def _trial_checkpoint_metrics(result_path):
    metrics_by_iteration = {}
    metrics_by_name = {}
    if not result_path.is_file():
        return metrics_by_iteration, metrics_by_name
    with result_path.open() as result_file:
        for line in result_file:
            if not line.strip():
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                continue
            iteration = result.get("training_iteration")
            timesteps = result.get("num_env_steps_sampled_lifetime")
            env_metrics = result.get("env_runners")
            if not isinstance(env_metrics, dict):
                continue
            episode_return = env_metrics.get("episode_return_mean")
            if not (
                isinstance(episode_return, (int, float))
                and not isinstance(episode_return, bool)
                and math.isfinite(episode_return)
            ):
                continue
            if not (
                isinstance(timesteps, (int, float))
                and not isinstance(timesteps, bool)
                and math.isfinite(timesteps)
            ):
                timesteps = 0.0
            metric = (
                float(episode_return),
                float(timesteps),
                iteration if (
                    isinstance(iteration, int)
                    and not isinstance(iteration, bool)
                ) else -1,
            )
            if isinstance(iteration, int) and not isinstance(iteration, bool):
                metrics_by_iteration[iteration] = metric
            checkpoint_name = result.get("checkpoint_dir_name")
            if (
                isinstance(checkpoint_name, str)
                and checkpoint_name.startswith("checkpoint_")
            ):
                metrics_by_name[checkpoint_name] = metric
    return metrics_by_iteration, metrics_by_name


def _checkpoint_pickle_argument(state_file, opcode, state_size):
    if opcode.arg is None:
        return None
    # pickletools readers allocate length-prefixed payloads in full. Inspect
    # their lengths first so tensors and saved environments can be skipped.
    length_prefixes = {
        "LONG1": (1, False),
        "LONG4": (4, True),
        "SHORT_BINSTRING": (1, False),
        "BINSTRING": (4, True),
        "SHORT_BINBYTES": (1, False),
        "BINBYTES": (4, False),
        "BINBYTES8": (8, False),
        "BYTEARRAY8": (8, False),
        "SHORT_BINUNICODE": (1, False),
        "BINUNICODE": (4, False),
        "BINUNICODE8": (8, False),
    }
    if opcode.name in length_prefixes:
        prefix_size, signed = length_prefixes[opcode.name]
        position = state_file.tell()
        prefix = state_file.read(prefix_size)
        if len(prefix) != prefix_size:
            raise ValueError("Truncated pickle argument length")
        size = int.from_bytes(prefix, "little", signed=signed)
        if size < 0 or size > state_size - state_file.tell():
            raise ValueError("Invalid pickle argument length")
        if size > 4096:
            state_file.seek(size, 1)
            return None
        state_file.seek(position)
    elif opcode.arg.n == pickletools.UP_TO_NEWLINE:
        # Legacy protocols use newline-delimited arguments, including strings.
        # Bound those reads too, retaining only small metadata arguments.
        argument = bytearray()
        oversized = False
        for _ in range(2 if opcode.name in ("GLOBAL", "INST") else 1):
            with tqdm(
                iter(lambda: state_file.readline(65536), b""),
                desc="Reading checkpoint text argument", unit="chunk",
                leave=False, delay=10,
            ) as chunks:
                for chunk in chunks:
                    if not oversized and len(argument) + len(chunk) <= 4096:
                        argument.extend(chunk)
                    else:
                        oversized = True
                    if chunk.endswith(b"\n"):
                        break
                else:
                    raise ValueError("Truncated pickle text argument")
        if oversized:
            return None
        return opcode.arg.reader(io.BytesIO(argument))
    return opcode.arg.reader(state_file)


def _checkpoint_training_iteration(checkpoint_path):
    state_path = checkpoint_path / "algorithm_state.pkl"
    if not state_path.is_file():
        return None
    integer_opcodes = {
        "INT",
        "BININT",
        "BININT1",
        "BININT2",
        "LONG",
        "LONG1",
        "LONG4",
    }
    found_key = False
    try:
        with state_path.open("rb") as state_file:
            state_size = state_file.seek(0, 2)
            state_file.seek(0)
            for code in tqdm(
                iter(lambda: state_file.read(1), b""),
                desc="Reading checkpoint metadata", unit="opcode",
                leave=False, delay=10,
            ):
                opcode = pickletools.code2op.get(code.decode("latin1"))
                if opcode is None or opcode.name == "STOP":
                    return None
                argument = _checkpoint_pickle_argument(
                    state_file, opcode, state_size,
                )
                if argument == "training_iteration":
                    found_key = True
                    continue
                if not found_key or opcode.name in (
                    "MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT", "FRAME",
                ):
                    continue
                if opcode.name in integer_opcodes:
                    return argument
                return None
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return None


def find_best_return_checkpoint(checkpoint_folder, show_progress=False, *, result_paths=None):
    """Return the highest-return checkpoint, optionally restricted to selected logs."""

    checkpoint_folder = Path(checkpoint_folder)
    if result_paths is None:
        result_paths = checkpoint_folder.rglob("result.json")
    candidates = []
    for result_path in tqdm(
        result_paths,
        desc="Selecting highest-return checkpoint",
        unit="trial",
        disable=not show_progress,
    ):
        trial_dir = result_path.parent
        metrics_by_iteration, metrics_by_name = (
            _trial_checkpoint_metrics(result_path)
        )
        for checkpoint_path in trial_dir.glob("checkpoint_*"):
            if not checkpoint_path.is_dir():
                continue
            if not (checkpoint_path / "rllib_checkpoint.json").is_file():
                continue
            metric = metrics_by_name.get(checkpoint_path.name)
            if metric is None:
                iteration = _checkpoint_training_iteration(checkpoint_path)
                metric = metrics_by_iteration.get(iteration)
            if metric is None:
                continue
            episode_return, timesteps, iteration = metric
            candidates.append((
                episode_return,
                timesteps,
                iteration,
                _checkpoint_number(checkpoint_path),
                checkpoint_path.stat().st_mtime,
                str(checkpoint_path),
                checkpoint_path,
            ))
    if not candidates:
        return None, None
    _, timesteps, _, _, _, _, checkpoint_path = max(candidates)
    return checkpoint_path.resolve(), timesteps


def find_checkpoint_at_timesteps(checkpoint_folder, target_timesteps, tolerance=20_000):
    """Select the nearest saved checkpoint, refusing distant substitutes."""
    if target_timesteps <= 0 or tolerance < 0:
        raise ValueError("Target timesteps must be positive and tolerance non-negative")
    candidates = []
    for result_path in tqdm(
        Path(checkpoint_folder).rglob("result.json"),
        desc="Matching checkpoint timesteps", unit="trial", leave=False, delay=10,
    ):
        by_iteration, by_name = {}, {}
        with result_path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                iteration = row.get("training_iteration")
                steps = row.get("num_env_steps_sampled_lifetime")
                if not (
                    isinstance(iteration, int) and not isinstance(iteration, bool)
                    and isinstance(steps, (int, float)) and not isinstance(steps, bool)
                    and math.isfinite(steps) and steps >= 0
                ):
                    continue
                by_iteration[iteration] = steps
                name = row.get("checkpoint_dir_name")
                if isinstance(name, str) and name.startswith("checkpoint_"):
                    by_name[name] = steps
        for checkpoint in tqdm(
            result_path.parent.glob("checkpoint_*"), desc="Reading saved checkpoint steps",
            unit="checkpoint", leave=False, delay=10,
        ):
            if not (checkpoint / "rllib_checkpoint.json").is_file():
                continue
            steps = by_name.get(checkpoint.name)
            if steps is None:
                steps = by_iteration.get(_checkpoint_training_iteration(checkpoint))
            if steps is None or abs(steps - target_timesteps) > tolerance:
                continue
            # On equal distance, prefer the checkpoint that reached the target.
            candidates.append((abs(steps - target_timesteps), steps < target_timesteps,
                               -steps, str(checkpoint), checkpoint, steps))
    if not candidates:
        return None, None
    *_, checkpoint, steps = min(candidates)
    return checkpoint.resolve(), steps
