# rctrl

"""Bounded, model-specific paths shared by local LLM runners and resume scans."""

import hashlib
import os
import re
from pathlib import Path


# Bump when planner/environment semantics change enough to invalidate comparisons.
LLM_RESULTS_VERSION = "v2"
LLM_RESULTS_ROOT = Path("llm_plans") / LLM_RESULTS_VERSION


def api_plan_directory(prompt, use_cheats):
    return LLM_RESULTS_ROOT / prompt / "api" / ("cheats" if use_cheats else "nocheats")


def short_component(value, limit=80):
    # ASCII bounds also bound encoded byte length. Hash changed names so long
    # common prefixes and distinct Unicode names do not collapse together.
    value = str(value)
    safe = re.sub(r"[^A-Za-z0-9_. ()-]", "_", value).strip(" .") or "unnamed"
    if safe == value and len(safe) <= limit:
        return safe
    digest = hashlib.sha256(value.encode()).hexdigest()[:16]
    return f"{safe[:limit - 17]}-{digest}"


def local_model_identity(model):
    # Match the submitter's $SCRATCH-relative model resolution without needing
    # access to the GGUF on the machine generating a dry-run script.
    path = Path(model).expanduser()
    if not path.is_absolute() and os.environ.get("SCRATCH"):
        path = Path(os.environ["SCRATCH"]) / path
    return os.path.normpath(str(path))


def local_model_key(model):
    identity = local_model_identity(model)
    label = re.sub(r"[^A-Za-z0-9_.-]", "-", Path(identity).stem)[:48]
    digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
    return f"{label or 'model'}-{digest}"


def local_plan_directory(prompt, model, train, use_cheats):
    return (
        LLM_RESULTS_ROOT / prompt / "local" / local_model_key(model)
        / ("train" if train else "test") / ("cheats" if use_cheats else "nocheats")
    )


def local_goal_root(model, train=False):
    return Path("llm_goal_plans") / LLM_RESULTS_VERSION / local_model_key(model) / ("train" if train else "test")
