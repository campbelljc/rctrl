## rctrl

"""Disk-backed construction metadata with bounded, process-local geometry reuse."""
from collections import OrderedDict
from collections.abc import Mapping
import hashlib
import pickle
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

import numpy as np


STORAGE_VERSION = 1
GEOMETRY_CACHE_BYTES = 2 * 1024 * 1024
GEOMETRY_SIZE_CACHE_ENTRIES = 4096
_geometry_size_cache = OrderedDict()
_geometry_cache = OrderedDict()
_geometry_cache_bytes = 0
_geometry_cache_lock = RLock()


def _memory_size(value, seen):
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(_memory_size(k, seen) + _memory_size(v, seen) for k, v in value.items())
    elif isinstance(value, (list, tuple)):
        size += sum(_memory_size(v, seen) for v in value)
    return size


def _load_geometry(filename):
    with _geometry_cache_lock:
        return _load_geometry_locked(filename)


def _load_geometry_locked(filename):
    global _geometry_cache_bytes
    if filename in _geometry_cache:
        shape, size = _geometry_cache.pop(filename)
        _geometry_cache[filename] = shape, size
        return shape
    with filename.open('rb') as f:
        shape = pickle.load(f)
    # Files are immutable, content-addressed exports. Retain only their byte
    # counts when the much larger geometry is evicted.
    key = filename.stem
    if key in _geometry_size_cache:
        size = _geometry_size_cache.pop(key)
    else:
        size = _memory_size(shape, set())
    _geometry_size_cache[key] = size
    if len(_geometry_size_cache) > GEOMETRY_SIZE_CACHE_ENTRIES:
        _geometry_size_cache.popitem(last=False)
    while _geometry_cache and _geometry_cache_bytes + size > GEOMETRY_CACHE_BYTES:
        _, (_, removed_size) = _geometry_cache.popitem(last=False)
        _geometry_cache_bytes -= removed_size
    # A single unusually large design must not become a permanent cache entry.
    if size <= GEOMETRY_CACHE_BYTES:
        _geometry_cache[filename] = shape, size
        _geometry_cache_bytes += size
    return shape


class ConstructionGeometry(Mapping):
    """Read-only shape lookup; identical exports share the same content hash."""
    def __init__(self, directory, files):
        self.directory = directory
        self.files = files

    def __getitem__(self, key):
        return _load_geometry(self.directory / (self.files[key] + '.pkl'))

    def __iter__(self):
        return iter(self.files)

    def __len__(self):
        return len(self.files)

    def __contains__(self, key):
        return key in self.files


def _directory(filename):
    return Path(filename).resolve().parent / 'construction_v1'


def _store(directory, value):
    encoded = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    key = hashlib.sha256(encoded).hexdigest()
    filename = directory / (key + '.pkl')
    if not filename.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as temp_dir:
            temp_path = Path(temp_dir) / 'data.pkl'
            temp_path.write_bytes(encoded)
            temp_path.replace(filename)
    return key


def store_construction_data(data, filename):
    if data is None or 'storage_version' in data:
        return data
    directory = _directory(filename)
    shapes = {key: _store(directory / 'geometry', shape) for key, shape in data['shapes'].items()}
    terrain = {key: value for key, value in data.items() if key != 'shapes'}
    terrain['surfaces'] = np.asarray(terrain['surfaces'], dtype=np.int32)
    return dict(storage_version=STORAGE_VERSION, version=data['version'],
                fingerprint=data.get('fingerprint'),
                map=_store(directory / 'maps', terrain), shapes=shapes)


def construction_files_exist(data, filename):
    if data.get('storage_version') != STORAGE_VERSION:
        return False
    directory = _directory(filename)
    return ((directory / 'maps' / (data['map'] + '.pkl')).is_file()
            and all((directory / 'geometry' / (key + '.pkl')).is_file() for key in data['shapes'].values()))


def load_construction_data(data, filename):
    if data is None or 'storage_version' not in data:
        return data
    if data['storage_version'] != STORAGE_VERSION:
        raise RuntimeError('Construction storage version mismatch; regenerate starting-map data')
    directory = _directory(filename)
    with (directory / 'maps' / (data['map'] + '.pkl')).open('rb') as f:
        result = pickle.load(f)
    result['shapes'] = ConstructionGeometry(directory / 'geometry', data['shapes'])
    return result
