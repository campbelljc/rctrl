# rctrl

"""Serialize an environment graph without its process-local simulator connection."""

import io
import pickle

import cloudpickle
import numpy as np

from bridge import Bridge
from gen_envs.target_schema import Target


def _new_checkpoint_target(target_class):
    return object.__new__(target_class)


def _restore_checkpoint_target(target, state):
    attributes, norm_func = state
    target.__setstate__(attributes)
    target.norm_func = norm_func


def _restore_array_view(base, dtype, shape, strides, offset, writeable):
    view = np.ndarray(shape, dtype=dtype, buffer=base, offset=offset, strides=strides)
    view.flags.writeable = writeable
    return view


class _EnvironmentPickler(cloudpickle.CloudPickler):
    def __init__(self, stream, spec):
        super().__init__(stream, protocol=pickle.HIGHEST_PROTOCOL)
        self.spec = spec

    def reducer_override(self, value):
        if type(value) is np.ndarray and isinstance(value.base, np.ndarray):
            base = value.base
            while isinstance(base.base, np.ndarray):
                base = base.base
            if not (base.flags.c_contiguous or base.flags.f_contiguous):
                raise ValueError("Cannot checkpoint an ndarray view with a non-contiguous backing array")
            offset = value.__array_interface__["data"][0] - base.__array_interface__["data"][0]
            # Ordinary ndarray pickle copies each view independently. Keep the
            # buffer shared so writes through channel slices update observations.
            return _restore_array_view, (
                base, value.dtype, value.shape, value.strides, offset, value.flags.writeable,
            )
        if isinstance(value, Target):
            # Target's ordinary pickle deliberately omits lambdas. Environment
            # checkpoints need them, including references back to this graph.
            # Apply state after memoizing the target to preserve cyclic closures.
            return (
                _new_checkpoint_target, (type(value),),
                (value.__getstate__(), value.norm_func), None, None,
                _restore_checkpoint_target,
            )
        return super().reducer_override(value)

    def persistent_id(self, value):
        if isinstance(value, Bridge):
            return "pathrl_bridge"
        if self.spec is not None and value is self.spec:
            return "pathrl_env_spec"
        return None


class _EnvironmentUnpickler(pickle.Unpickler):
    def __init__(self, stream, bridge, spec):
        super().__init__(stream)
        self.bridge = bridge
        self.spec = spec

    def find_class(self, module, name):
        # Older snapshots store the reducer functions under their original module.
        if module in ("environment_checkpoint", "checkpoint_environment"):
            module = __name__
        return super().find_class(module, name)

    def persistent_load(self, identity):
        if identity == "pathrl_env_spec":
            return self.spec
        if identity != "pathrl_bridge" or self.bridge is None:
            raise pickle.UnpicklingError("Invalid environment bridge reference")
        return self.bridge


def get_environment_checkpoint(env):
    stream = io.BytesIO()
    _EnvironmentPickler(stream, env.spec).dump(env)
    simulator = None
    if env.bridge is not None and env.cur_episode >= 0:
        simulator = env.bridge.get_checkpoint_state()
    return {"version": 1, "environment": stream.getvalue(), "simulator": simulator}


def restore_environment_checkpoint(env, state):
    if state["version"] != 1:
        raise ValueError("Unsupported environment checkpoint version")
    restored = _EnvironmentUnpickler(io.BytesIO(state["environment"]), env.bridge, env.spec).load()
    if type(restored) is not type(env) or restored.worker_index != env.worker_index:
        raise ValueError("Environment checkpoint class or worker does not match")
    saved_state = vars(restored)
    restored._initialize_instance_state(saved_state, saved_build_state=saved_state)
    if state["simulator"] is not None:
        if env.bridge is None:
            raise ValueError("A live simulator is required to restore this episode")
        env.bridge.set_checkpoint_state(state["simulator"])
    restored.port_offset = env.port_offset
    return restored
