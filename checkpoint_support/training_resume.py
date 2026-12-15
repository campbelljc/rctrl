# rctrl

"""Keep a resumed Tune trial's configuration and training inputs unchanged."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import warnings

import cloudpickle
from tqdm import tqdm

CONFIG_FILENAME = "pathrl_training_config.pkl"
MANIFEST_FILENAME = "pathrl_training_manifest.json"
MANIFEST_VERSION = 1


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in tqdm(
            iter(lambda: source.read(1024 * 1024), b""),
            total=(path.stat().st_size + 1024 * 1024 - 1) // (1024 * 1024),
            desc=f"Hashing {path.name}", unit="MiB", leave=False, delay=10,
        ):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime_versions():
    return {
        "python": ".".join(str(value) for value in sys.version_info[:3]),
        **{
            name: importlib.metadata.version(name)
            for name in ("ray", "torch", "numpy", "gymnasium", "scipy", "networkx")
        },
    }


def _source_files(project_dir):
    sources = set()
    for module in tuple(sys.modules.values()):
        if module is None or not hasattr(module, "__file__") or not module.__file__:
            continue
        path = Path(module.__file__).resolve()
        # PyTorch's synthetic modules advertise nonexistent relative filenames.
        if path.suffix == ".py" and path.is_relative_to(project_dir) and path.is_file():
            sources.add(path)
    # Environment serialization is imported lazily on the first checkpoint.
    support_dir = project_dir / "checkpoint_support"
    sources.update(
        support_dir / filename
        for filename in ("checkpoint_environment.py", "checkpoint_env_runner.py", "checkpoint_rng.py")
        if (support_dir / filename).is_file()
    )
    return sources


def _asset_files(project_dir, env_config):
    from gen_envs.helpers import get_parks

    assets = set()
    for filename in get_parks(env_config):
        path = Path(filename)
        if not path.is_absolute():
            path = project_dir / path
        prepared = project_dir / "saved_parks" / f"{path.stem}_rl.park"
        assets.update(candidate for candidate in (path, prepared) if candidate.is_file())
    snapshot = env_config.get("park_snapshot_filename")
    if snapshot:
        path = Path(snapshot)
        assets.add(path if path.is_absolute() else project_dir / path)
    for filename in ("default_tracks.dill", "rollercoaster_tracks.dill", "rct2_cache.pkl"):
        path = project_dir / filename
        if path.is_file():
            assets.add(path)
    assets.update(
        path for path in (project_dir / "tracks").glob("*")
        if path.is_file() and path.suffix.lower() in (".td6", ".td9")
    )
    return assets


def _dependencies(config, project_dir, executable):
    files = _source_files(project_dir) | _asset_files(project_dir, config["env_config"])
    if _ignore_v1_files(config):
        files = {path for path in files if not path.is_relative_to(project_dir / "v1")}
    dependencies = {}
    for path in files:
        path = path.resolve()
        key = str(path.relative_to(project_dir)) if path.is_relative_to(project_dir) else str(path)
        dependencies[key] = path
    dependencies["@openrct2"] = executable
    return dependencies


def _ignore_v1_files(config):
    env = config.get("env")
    if isinstance(env, type):
        modules = {base.__module__ for base in env.__mro__}
        if any(module == "v1" or module.startswith("v1.") for module in modules):
            return False
        return "gen_envs.rct" in modules
    return env in (
        "gen_envs.rct.RCTEnv", "gen_envs.llm.LLMActionMaskRCTEnv",
        "smerl.rct.SmerlRCTEnv", "goals.goal_conditioned_rct.GoalConditionedRCTEnv",
    )


def _initialized_asset_files(project_dir, env_config):
    from gen_envs.helpers import get_parks

    assets = set()
    for filename in get_parks(env_config):
        path = project_dir / "starting_map_data" / (Path(filename).name + ".pkl")
        if not path.is_file():
            continue
        assets.add(path)
        with path.open("rb") as source:
            starting_map = cloudpickle.load(source)
        data = starting_map.construction_data
        if data is None or "storage_version" not in data:
            continue
        construction_dir = path.parent / "construction_v1"
        assets.add(construction_dir / "maps" / (data["map"] + ".pkl"))
        assets.update(
            construction_dir / "geometry" / (key + ".pkl")
            for key in data["shapes"].values()
        )
    return assets


def _paths(project_dir, executable):
    if project_dir is None or executable is None:
        from paths import PROJECT_DIR, RCT_EXECUTABLE

        project_dir = PROJECT_DIR if project_dir is None else project_dir
        executable = RCT_EXECUTABLE if executable is None else executable
    return Path(project_dir).resolve(), Path(executable).resolve()


def save_training_configuration(directory, config, *, project_dir=None, executable=None):
    """Save resolved object-valued settings before Tune replaces them with references."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / CONFIG_FILENAME
    manifest_path = directory / MANIFEST_FILENAME
    if config_path.exists() or manifest_path.exists():
        raise ValueError(f"Training configuration already exists at {directory}; resume this run instead")
    project_dir, executable = _paths(project_dir, executable)
    dependencies = _dependencies(config, project_dir, executable)
    data = cloudpickle.dumps(config)
    manifest = {
        "version": MANIFEST_VERSION,
        "config_sha256": hashlib.sha256(data).hexdigest(),
        "runtime_versions": _runtime_versions(),
        "files": {
            name: _file_digest(path)
            for name, path in tqdm(
                sorted(dependencies.items()), desc="Fingerprinting training inputs",
                unit="file", delay=10,
            )
        },
    }
    config_tmp = config_path.with_suffix(".pkl.tmp")
    manifest_tmp = manifest_path.with_suffix(".json.tmp")
    config_tmp.write_bytes(data)
    manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(config_tmp, config_path)
    os.replace(manifest_tmp, manifest_path)


def _check_manifest(directory, project_dir, executable):
    manifest = json.loads((directory / MANIFEST_FILENAME).read_text())
    if manifest["version"] != MANIFEST_VERSION:
        raise ValueError(f"Unsupported training manifest version: {manifest['version']}")
    config_path = directory / CONFIG_FILENAME
    data = config_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["config_sha256"]:
        raise ValueError(f"Saved training configuration is corrupt: {config_path}")
    config = cloudpickle.loads(data)
    if not isinstance(config, dict) or "env_config" not in config:
        raise ValueError(f"Invalid saved training configuration at {directory}")
    ignore_v1 = _ignore_v1_files(config)
    changes = []
    versions = _runtime_versions()
    for name, version in manifest["runtime_versions"].items():
        if versions.get(name) != version:
            changes.append(f"{name}: {version} -> {versions.get(name)}")
    for name, expected in tqdm(
        sorted(manifest["files"].items()), desc="Checking training inputs",
        unit="file", delay=10,
    ):
        if ignore_v1 and Path(name).is_relative_to("v1"):
            continue
        path = executable if name == "@openrct2" else project_dir / name
        actual = _file_digest(path) if path.is_file() else None
        if actual != expected:
            changes.append(name)
    if changes:
        raise ValueError(
            "Cannot resume with changed training code, assets, simulator, or dependencies: "
            + ", ".join(changes)
            + ". Restore the original inputs or start a new experiment."
        )
    return manifest


def finalize_training_configuration(directory, *, project_dir=None, executable=None):
    """Pin inputs generated during environment setup before any training updates."""
    directory = Path(directory)
    if not (directory / MANIFEST_FILENAME).is_file():
        return
    project_dir, executable = _paths(project_dir, executable)
    manifest = _check_manifest(directory, project_dir, executable)
    config_path = directory / CONFIG_FILENAME
    data = config_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["config_sha256"]:
        raise ValueError(f"Saved training configuration is corrupt: {config_path}")
    config = cloudpickle.loads(data)
    dependencies = _dependencies(config, project_dir, executable)
    for path in _initialized_asset_files(project_dir, config["env_config"]):
        path = path.resolve()
        key = str(path.relative_to(project_dir)) if path.is_relative_to(project_dir) else str(path)
        dependencies[key] = path
    additions = sorted(
        (name, path) for name, path in dependencies.items()
        if name not in manifest["files"]
    )
    for name, path in tqdm(additions, desc="Fingerprinting initialized training inputs", unit="file", delay=10):
        manifest["files"][name] = _file_digest(path)
    if additions:
        manifest_path = directory / MANIFEST_FILENAME
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, manifest_path)


def load_training_configuration(directory, *, project_dir=None, executable=None):
    """Use the original module specification, never freshly reconstructed defaults."""
    directory = Path(directory)
    project_dir, executable = _paths(project_dir, executable)
    config_path = directory / CONFIG_FILENAME
    manifest_path = directory / MANIFEST_FILENAME
    if config_path.is_file() and manifest_path.is_file():
        manifest = _check_manifest(directory, project_dir, executable)
        data = config_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["config_sha256"]:
            raise ValueError(f"Saved training configuration is corrupt: {config_path}")
        config = cloudpickle.loads(data)
    elif config_path.exists() or manifest_path.exists():
        raise ValueError(f"Incomplete saved training configuration at {directory}")
    else:
        # Previous versions already saved the fully resolved config in params.pkl.
        # This project creates one trial per named ablation/seed experiment.
        candidates = sorted(directory.glob("*/params.pkl"))
        if len(candidates) != 1:
            raise ValueError(
                f"Expected one original trial params.pkl at {directory}, found {len(candidates)}. "
                "Cannot safely reconstruct the training configuration from current defaults."
            )
        with candidates[0].open("rb") as source:
            config = cloudpickle.load(source)
        if not isinstance(config, dict) or "env_config" not in config:
            raise ValueError(f"Invalid saved training configuration at {candidates[0]}")
        warnings.warn(
            "Resuming a legacy checkpoint with its original training configuration. "
            "Its original code/assets cannot be verified, and RNG, sampler, episode, "
            "and adaptive learner state omitted by that checkpoint cannot be recovered. "
            "New checkpoints will preserve the additional state.",
            RuntimeWarning,
        )
        save_training_configuration(directory, config, project_dir=project_dir, executable=executable)
    if not isinstance(config, dict) or "env_config" not in config:
        raise ValueError(f"Invalid saved training configuration at {directory}")
    return config
