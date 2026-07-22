from __future__ import annotations

import io
import pickle
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - torch is optional on this host
    torch = None


_DTYPE_BY_STORAGE = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "BFloat16Storage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


@dataclass
class StorageRef:
    storage_type: str
    key: str
    location: str
    size: int


@dataclass
class TensorMeta:
    storage: StorageRef
    storage_offset: int
    size: tuple[int, ...]
    stride: tuple[int, ...]
    requires_grad: bool = False


class _DummyHistory(dict):
    """Placeholder for notebook-local history classes inside checkpoints."""


class _MetaUnpickler(pickle.Unpickler):
    def __init__(self, file: io.BytesIO) -> None:
        super().__init__(file)
        self._storage_types: dict[str, type[Any]] = {}

    def persistent_load(self, pid: Any) -> StorageRef:
        if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
            _, storage_type_obj, key, location, size = pid[:5]
            storage_type = getattr(storage_type_obj, "__name__", str(storage_type_obj))
            return StorageRef(storage_type, str(key), str(location), int(size))
        raise pickle.UnpicklingError(f"Unsupported persistent id: {pid!r}")

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch" and name.endswith("Storage"):
            storage_type = self._storage_types.get(name)
            if storage_type is None:
                storage_type = type(name, (), {})
                self._storage_types[name] = storage_type
            return storage_type
        if module == "torch._utils" and name in {"_rebuild_tensor", "_rebuild_tensor_v2"}:
            def rebuild_tensor(storage: StorageRef, storage_offset: int, size: Any, stride: Any, requires_grad: Any = None, backward_hooks: Any = None, metadata: Any = None) -> TensorMeta:
                return TensorMeta(storage=storage, storage_offset=int(storage_offset), size=tuple(int(item) for item in size), stride=tuple(int(item) for item in stride), requires_grad=bool(requires_grad or False))

            return rebuild_tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            def rebuild_parameter(data: Any, requires_grad: bool, backward_hooks: Any) -> Any:
                if isinstance(data, TensorMeta):
                    data.requires_grad = bool(requires_grad)
                return data

            return rebuild_parameter
        if module == "__main__":
            return _DummyHistory
        if module in {"builtins", "__builtin__"}:
            import builtins

            if hasattr(builtins, name):
                return getattr(builtins, name)
        raise pickle.UnpicklingError(f"Unsupported pickle global: {module}.{name}")


class TorchArchiveReader:
    def __init__(self, path: Path | str, *, as_torch: bool | None = None) -> None:
        self.path = Path(path)
        self._zip = zipfile.ZipFile(self.path)
        self.prefix = next(name.split("/", 1)[0] for name in self._zip.namelist() if "/" in name)
        self.as_torch = bool(torch is not None) if as_torch is None else bool(as_torch and torch is not None)

    def close(self) -> None:
        self._zip.close()

    def __enter__(self) -> "TorchArchiveReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _metadata(self) -> Any:
        raw = self._zip.read(f"{self.prefix}/data.pkl")
        return _MetaUnpickler(io.BytesIO(raw)).load()

    def _load_tensor(self, meta: TensorMeta) -> Any:
        dtype = _DTYPE_BY_STORAGE.get(meta.storage.storage_type)
        if dtype is None:
            raise KeyError(f"Unsupported storage type {meta.storage.storage_type}")
        raw = self._zip.read(f"{self.prefix}/data/{meta.storage.key}")
        array = np.frombuffer(raw, dtype=dtype, count=meta.storage.size)
        byte_strides = tuple(int(step) * np.dtype(dtype).itemsize for step in meta.stride)
        base = array[meta.storage_offset :]
        view = np.lib.stride_tricks.as_strided(base, shape=meta.size, strides=byte_strides).copy()
        if self.as_torch:
            return torch.from_numpy(view)
        return view

    def _materialize(self, value: Any) -> Any:
        if isinstance(value, TensorMeta):
            return self._load_tensor(value)
        if isinstance(value, OrderedDict):
            return OrderedDict((key, self._materialize(item)) for key, item in value.items())
        if isinstance(value, dict):
            return {key: self._materialize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._materialize(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._materialize(item) for item in value)
        return value

    def load(self) -> Any:
        return self._materialize(self._metadata())


def load_torch_archive(path: Path | str, *, as_torch: bool | None = None) -> Any:
    with TorchArchiveReader(path, as_torch=as_torch) as reader:
        return reader.load()
