
import sys, types, os, tempfile, importlib.util
import torch

# stub heavy modules so stream_common imports without ttnn / tt-metal
for n in ["loguru", "models", "models.demos", "models.demos.blackhole", "models.demos.blackhole.qwen36",
          "models.demos.blackhole.qwen36.tt", "models.demos.blackhole.qwen36.tt.model",
          "models.demos.blackhole.qwen36.tt.model_config", "models.demos.blackhole.qwen36.tt.layer",
          "models.demos.blackhole.qwen36.utils", "models.demos.blackhole.qwen36.utils.substate", "ttnn",
          "native_checkpoint"]:
    sys.modules.setdefault(n, types.ModuleType(n))
sys.modules["loguru"].logger = types.SimpleNamespace(info=print, warning=print)
sys.modules["models.demos.blackhole.qwen36.tt.model"].Qwen36Model = object
sys.modules["models.demos.blackhole.qwen36.tt.model_config"].Qwen36ModelArgs = object

spec = importlib.util.spec_from_file_location("stream_common", "/mnt/backup/lottolabs/stream_common.py")
sc = importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)

loads = []
class Owner:
    def __init__(self):
        self._tensors = {
            "layers.0.mlp.gate_proj.weight": {"shape": [6, 4], "restored_torch_dtype": "torch.bfloat16"},
            "layers.0.mlp.up_proj.weight": {"shape": [6, 4], "restored_torch_dtype": "torch.bfloat16"},
            "layers.0.input_layernorm.weight": {"shape": [4], "restored_torch_dtype": "torch.bfloat16"},
            "tok_embeddings.weight": {"shape": [8, 4], "restored_torch_dtype": "torch.bfloat16"},
            "layers.1.mlp.gate_proj.weight": {"shape": [6, 4], "restored_torch_dtype": "torch.bfloat16"},
        }
        g = torch.Generator().manual_seed(0)
        self.data = {k: torch.randn(v["shape"], generator=g).to(torch.bfloat16) for k, v in self._tensors.items()}
    def _load(self, name):
        loads.append(name)
        return self.data[name].clone()

class LazyDict(dict):
    pass

o = Owner()
sd = {k: sc.LazyTensor(o, k) for k in o._tensors}

# key-filtered substate
def substate(state, key):
    prefix = f"{key}."
    return {k[len(prefix):]: state[k] for k in state.keys() if k.startswith(prefix)}
sub = substate(sd, "layers.0.mlp")
assert set(sub) == {"gate_proj.weight", "up_proj.weight"}
assert loads == [], loads
print("substate: no loads OK")

# metadata without loads
assert tuple(sub["gate_proj.weight"].shape) == (6, 4)
assert sub["gate_proj.weight"].shape[1] // 32 == 0
assert sub["gate_proj.weight"].dtype == torch.bfloat16
assert loads == []
print("shape/dtype metadata: no loads OK")

# recipe replay equals eager
t = sub["gate_proj.weight"].to(torch.bfloat16).T.contiguous()
assert loads == []
real = t._materialize()
assert torch.equal(real, o.data["layers.0.mlp.gate_proj.weight"].to(torch.bfloat16).T.contiguous())
n = sub["layers.0.input_layernorm.weight"] if "layers.0.input_layernorm.weight" in sub else sd["layers.0.input_layernorm.weight"]
r2 = n.unsqueeze(0).view(1, 1, 4).reshape([1, 1, 2, 2])._materialize()
assert torch.equal(r2, o.data["layers.0.input_layernorm.weight"].unsqueeze(0).view(1, 1, 4).reshape([1, 1, 2, 2]))
e = sd["tok_embeddings.weight"].unsqueeze(0).unsqueeze(0)._materialize()
assert torch.equal(e, o.data["tok_embeddings.weight"].unsqueeze(0).unsqueeze(0))
print("recipe replay matches eager OK; loads:", loads)

# torch.cat on proxies materializes only those
loads.clear()
packed = torch.cat([sub["up_proj.weight"].to(torch.bfloat16).T.contiguous(), sub["gate_proj.weight"].to(torch.bfloat16).T.contiguous()], dim=-1)
assert packed.shape == (4, 12) and sorted(loads) == ["layers.0.mlp.gate_proj.weight", "layers.0.mlp.up_proj.weight"], loads
print("torch.cat materializes only operands OK")

# norm offset add
loads.clear()
x = sd["layers.0.input_layernorm.weight"] + 1.0
assert loads == ["layers.0.input_layernorm.weight"]
print("add materializes OK")

# cache-aware as_tensor
loads.clear()
calls = []
ttnn = sys.modules["ttnn"]
ttnn.ROW_MAJOR_LAYOUT = types.SimpleNamespace(name="ROW_MAJOR_LAYOUT")
ttnn.TILE_LAYOUT = types.SimpleNamespace(name="TILE_LAYOUT")
ttnn.as_tensor = lambda tensor, dtype=None, **kw: calls.append(("orig", tuple(tensor.shape))) or "built"
class FB:
    @staticmethod
    def load_tensor_flatbuffer(path, device=None):
        calls.append(("cache", path)); return "cached"
ttnn._ttnn = types.SimpleNamespace(tensor=FB)
sc._install_cache_aware_as_tensor()
d = tempfile.mkdtemp()
cf = os.path.join(d, "mlp.gate_proj.weight")
bfp4 = types.SimpleNamespace(name="BFLOAT4_B")
# miss -> materializes and calls orig
r = ttnn.as_tensor(sd["layers.1.mlp.gate_proj.weight"].T.contiguous(), dtype=bfp4, layout=ttnn.TILE_LAYOUT, cache_file_name=cf)
assert r == "built" and loads == ["layers.1.mlp.gate_proj.weight"], (r, loads)
# hit -> no reconstruction
open(cf + "_dtype_BFLOAT4_B_layout_TILE_LAYOUT.tensorbin", "wb").close()
loads.clear()
r = ttnn.as_tensor(sd["layers.1.mlp.gate_proj.weight"].T.contiguous(), dtype=bfp4, layout=ttnn.TILE_LAYOUT, cache_file_name=cf)
assert r == "cached" and loads == [], (r, loads)
print("cache hit skips reconstruction; miss builds once OK:", calls, sc._STATS)
