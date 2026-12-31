# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Model construction entry point (gpt_oss/gemma4 create_tt_model convention).

TinyTens streaming override (bind-mounted over models/demos/blackhole/qwen36/tt/common.py).

Why: the stock native loader (native_checkpoint.load_native_checkpoint) reconstructs all 994
checkpoint tensors as host torch BF16 (~54 GB) before the model uploads them, which OOM-killed
the engine on the 30 GiB host "tens" and tripped the DeepSeek queue's 6 GiB safety stop.

What this override does, without touching any other file in the image:
 1. Replaces native_checkpoint.load_native_checkpoint with a lazy Mapping. Indexing one key
    reconstructs exactly one tensor (same checks as the stock loader), so nothing is held.
 2. Rebinds qwen36.tt.layer.substate (imported by name) to a key-filtered version that only
    indexes the keys under the requested prefix, instead of iterating state.items() (which on a
    lazy Mapping would reconstruct every tensor).
 3. Returns lazy tensor proxies from the lazy Mapping. A proxy carries only the manifest
    shape/dtype and a recipe of view ops (.T, .contiguous(), .to(dtype), .unsqueeze(), .view(),
    .reshape()). When ttnn.as_tensor receives a proxy and that weight's tensor cache file already
    exists, the cached tensorbin is loaded and the checkpoint tensor is never reconstructed.
    Otherwise the proxy materializes exactly one tensor (replaying its recipe) and the stock
    as_tensor runs, writing the cache file, so the cache fills one tensor at a time as layers
    are built. Any other torch op on a proxy materializes it first.
 4. Runs gc.collect() after each decoder layer is built and logs host RSS / cache file count.
"""
import gc
import os

from loguru import logger

from models.demos.blackhole.qwen36.tt.model import Qwen36Model
from models.demos.blackhole.qwen36.tt.model_config import Qwen36ModelArgs

_STREAM = os.environ.get("TINYTENS_STREAM_LOAD", "1") != "0"
_STATS = {"reconstructed": 0, "cache_hits_skipped_host": 0, "cache_miss_writes": 0}


def _status_mib(key):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def _rss_mib():
    return _status_mib("VmRSS:")


def _hwm_mib():
    return _status_mib("VmHWM:")


def _count_cache(cache_path):
    if not os.path.isdir(cache_path):
        return 0
    return sum(len([f for f in fs if f.endswith(".tensorbin")]) for _, _, fs in os.walk(cache_path))


def _install_lazy_native_loader():
    import sys
    from collections.abc import Mapping
    from pathlib import Path

    import native_checkpoint as nc

    if getattr(nc, "_tinytens_lazy", False):
        return

    class LazyNativeStateDict(Mapping):
        """Reconstructs one tensor per __getitem__; holds no tensor data itself."""

        def __init__(self, root, manifest):
            self._root = root
            self._manifest = manifest
            self._tensors = manifest["tensors"]

        def __len__(self):
            return len(self._tensors)

        def __iter__(self):
            return iter(self._tensors)

        def __contains__(self, key):
            return key in self._tensors

        def __getitem__(self, name):
            if name not in self._tensors:
                raise KeyError(name)
            return LazyTensor(self, name)

        def _load(self, name):
            import torch
            import ttnn
            from safetensors import safe_open

            entry = self._tensors[name]
            path = nc.local_file(self._root, entry["file"])
            if entry["storage"] == "ttnn-tile":
                if entry["precision"] != nc.tensor_precision(name, self._manifest["precision"]):
                    raise ValueError(f"Tensor precision disagrees with checkpoint plan: {name}")
                tensor = ttnn.load_tensor(str(path))
                if list(tensor.shape) != entry["native_shape"] or tensor.dtype != getattr(
                    ttnn, nc.DTYPES[entry["precision"]]
                ):
                    raise ValueError(f"Native tensor shape/dtype mismatch: {name}")
                if tensor.layout != ttnn.TILE_LAYOUT:
                    raise ValueError(f"Native tensor layout mismatch: {name}")
                value = ttnn.to_torch(tensor).to(torch.bfloat16).T.contiguous()
                del tensor
            elif entry["storage"] == "safetensors-lossless":
                with safe_open(str(path), framework="pt", device="cpu") as source:
                    value = source.get_tensor(name)
            else:
                raise ValueError(f"Unsupported tensor storage: {name}")
            if list(value.shape) != entry["shape"] or str(value.dtype) != entry["restored_torch_dtype"]:
                raise ValueError(f"Restored tensor shape/dtype mismatch: {name}")
            if entry["storage"] == "safetensors-lossless" and nc.tensor_hash(value) != entry["tensor_sha256"]:
                raise ValueError(f"Restored lossless tensor differs from exported values: {name}")
            return value

    def load_native_checkpoint(root, verify_hashes=True, allow_unverified=False):
        root = Path(root).resolve()
        manifest = nc.read_manifest(root)
        if verify_hashes:
            nc.verify_files(root, manifest)
        if not allow_unverified:
            nc.require_equivalence(root, manifest)
        if not {"tok_embeddings.weight", "output.weight", "norm.weight"} <= set(manifest["tensors"].keys()):
            raise ValueError("Native checkpoint is missing required top-level tensors")
        logger.info(
            f"[tinytens] streaming native checkpoint: {len(manifest['tensors'])} tensors loaded one at a time "
            f"| rss={_rss_mib()} MiB"
        )
        return LazyNativeStateDict(root, manifest)

    nc.load_native_checkpoint = load_native_checkpoint
    nc._tinytens_lazy = True
    sys.modules["native_checkpoint"] = nc


def _install_lazy_substate():
    import itertools
    from models.demos.blackhole.qwen36.tt import layer as layer_mod
    from models.demos.blackhole.qwen36.utils import substate as sub_mod

    def substate(state, key):
        prefix = f"{key}."
        prefix_len = len(prefix)
        return {k[prefix_len:]: state[k] for k in state.keys() if k.startswith(prefix)}

    def has_substate(state, key):
        prefix = f"{key}."
        return any(k.startswith(prefix) for k in state.keys())

    def indexed_substates(state, key):
        result = []
        for i in itertools.count():
            s = substate(state, f"{key}.{i}")
            if not s:
                return result
            result.append(s)
        return result

    sub_mod.substate = substate
    sub_mod.has_substate = has_substate
    sub_mod.indexed_substates = indexed_substates
    layer_mod.substate = substate


class LazyTensor:
    """Proxy for one checkpoint tensor plus a recipe of view ops; materializes on demand."""

    __slots__ = ("_owner", "_name", "_ops", "_shape", "_dtype", "_real")

    def __init__(self, owner, name, ops=(), shape=None, dtype=None):
        self._owner = owner
        self._name = name
        self._ops = tuple(ops)
        e = owner._tensors[name]
        self._shape = tuple(e["shape"]) if shape is None else tuple(shape)
        self._dtype = e["restored_torch_dtype"] if dtype is None else dtype
        self._real = None

    def _derive(self, op, shape=None, dtype=None):
        t = LazyTensor(self._owner, self._name, self._ops + (op,), shape or self._shape, dtype or self._dtype)
        t._real = None if self._real is None else None
        return t

    def _materialize(self):
        if self._real is None:
            import torch

            v = self._owner._load(self._name)
            for op in self._ops:
                kind = op[0]
                if kind == "T":
                    v = v.T
                elif kind == "contiguous":
                    v = v.contiguous()
                elif kind == "to":
                    v = v.to(op[1])
                elif kind == "unsqueeze":
                    v = v.unsqueeze(op[1])
                elif kind == "view":
                    v = v.view(*op[1])
                elif kind == "reshape":
                    v = v.reshape(*op[1])
                else:
                    raise RuntimeError(f"unknown lazy op {kind}")
            self._real = v
            _STATS["reconstructed"] += 1
        return self._real

    # view ops stay lazy
    @property
    def T(self):
        return self._derive("T", shape=tuple(reversed(self._shape)) if len(self._shape) == 2 else self._shape)

    def contiguous(self, *a, **k):
        return self._derive(("contiguous",))

    def to(self, *a, **k):
        dt = a[0] if a and isinstance(a[0], str) or (a and "dtype" in type(a[0]).__name__) else k.get("dtype")
        name = None
        if dt is not None:
            name = dt if isinstance(dt, str) else f"torch.{dt}".replace("torch.torch.", "torch.")
        return self._derive(("to", dt), dtype=name)

    def unsqueeze(self, dim):
        s = list(self._shape)
        s.insert(dim if dim >= 0 else dim + len(s) + 1, 1)
        return self._derive(("unsqueeze", dim), shape=s)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        return self._derive(("view", shape), shape=shape)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        return self._derive(("reshape", shape), shape=shape)

    # metadata without loading
    @property
    def shape(self):
        import torch

        return torch.Size(self._shape)

    def dim(self):
        return len(self._shape)

    def numel(self):
        n = 1
        for d in self._shape:
            n *= d
        return n

    @property
    def dtype(self):
        import torch

        if isinstance(self._dtype, str):
            return getattr(torch, self._dtype.replace("torch.", ""))
        return self._dtype

    def __len__(self):
        return self._shape[0]

    # everything else materializes
    def __getattr__(self, item):
        if item.startswith("_"):
            raise AttributeError(item)
        return getattr(self._materialize(), item)

    def __getitem__(self, idx):
        return self._materialize()[idx]

    def __add__(self, other):
        return self._materialize() + other

    def __radd__(self, other):
        return other + self._materialize()

    def __mul__(self, other):
        return self._materialize() * other

    def __rmul__(self, other):
        return other * self._materialize()

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        def unwrap(x):
            if isinstance(x, LazyTensor):
                return x._materialize()
            if isinstance(x, (list, tuple)):
                return type(x)(unwrap(y) for y in x)
            return x

        return func(*unwrap(tuple(args)), **{k: unwrap(v) for k, v in (kwargs or {}).items()})


def _install_cache_aware_as_tensor():
    import ttnn

    if getattr(ttnn, "_tinytens_cache_aware", False):
        return
    orig = ttnn.as_tensor

    def as_tensor(tensor, dtype=None, *args, **kwargs):
        if isinstance(tensor, LazyTensor):
            cache_file_name = kwargs.get("cache_file_name")
            if cache_file_name is not None and not args and kwargs.get("preprocess") is None:
                layout = kwargs.get("layout", ttnn.ROW_MAJOR_LAYOUT)
                dtype_name = dtype.name if dtype is not None else "None"
                layout_name = layout.name if layout is not None else "None"
                path = f"{cache_file_name}_dtype_{dtype_name}_layout_{layout_name}.tensorbin"
                if os.path.isfile(path):
                    try:
                        cached = ttnn._ttnn.tensor.load_tensor_flatbuffer(path, device=kwargs.get("device"))
                        _STATS["cache_hits_skipped_host"] += 1
                        return cached
                    except RuntimeError as e:
                        logger.warning(f"[tinytens] cache load failed for {path}: {e}; rebuilding from checkpoint")
            _STATS["cache_miss_writes"] += 1
            tensor = tensor._materialize()
        return orig(tensor, dtype, *args, **kwargs)

    ttnn.as_tensor = as_tensor
    ttnn._tinytens_cache_aware = True


def _install_layer_gc():
    from models.demos.blackhole.qwen36.tt import model as model_mod

    layer_cls = model_mod.Qwen36DecoderLayer
    if getattr(layer_cls, "_tinytens_gc", False):
        return
    orig_init = layer_cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        gc.collect()
        idx = args[3] if len(args) > 3 else "?"
        logger.info(f"[tinytens] layer {idx} built | rss={_rss_mib()} MiB hwm={_hwm_mib()} MiB | {_STATS}")

    layer_cls.__init__ = __init__
    layer_cls._tinytens_gc = True


def create_tt_model(
    mesh_device,
    max_batch_size=1,
    max_seq_len=2048,
    n_layers=None,
    layer_indices=None,
    hf_model=None,
):
    """Build the Qwen3.5-9B model. Returns (args, model, state_dict)."""
    if hf_model is not None:
        os.environ["HF_MODEL"] = hf_model

    args = Qwen36ModelArgs(
        mesh_device=mesh_device,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
    )
    if layer_indices is not None:
        layer_indices = list(layer_indices)
        assert layer_indices, "layer_indices must be non-empty"
        assert all(
            0 <= i < len(args.attention_type_list) for i in layer_indices
        ), f"layer_indices {layer_indices} out of range [0, {len(args.attention_type_list)})"
        args.layer_indices = layer_indices
        args.n_layers = len(layer_indices)
    elif n_layers is not None:
        args.n_layers = n_layers
        args.attention_type_list = args.attention_type_list[:n_layers]

    if _STREAM:
        _install_lazy_native_loader()
        _install_lazy_substate()
        _install_cache_aware_as_tensor()
        _install_layer_gc()

    logger.info("Loading + remapping weights via Qwen36ModelArgs.load_state_dict()...")
    state_dict = args.load_state_dict()
    cache_path = args.weight_cache_path()
    if _STREAM:
        logger.info(
            f"[tinytens] tensor cache {cache_path}: {_count_cache(cache_path)} tensorbin files before build "
            f"| rss={_rss_mib()} MiB"
        )
    model = Qwen36Model(mesh_device, args, state_dict, tensor_cache_path=cache_path)
    if _STREAM:
        gc.collect()
        logger.info(
            f"[tinytens] model built | tensor cache: {_count_cache(cache_path)} tensorbin files "
            f"| rss={_rss_mib()} MiB hwm={_hwm_mib()} MiB | {_STATS}"
        )
    return args, model, state_dict
