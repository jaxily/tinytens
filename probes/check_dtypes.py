"""Check which low-bit dtypes and memory helpers the installed ttnn exposes."""
import ttnn

candidates = [
    "bfloat16",
    "bfloat8_b",
    "bfloat4_b",
    "bfloat2_b",
    "mxfp4",
    "mxint2",
    "int32",
    "uint8",
    "uint16",
    "uint32",
]
print("ttnn version/file:", getattr(ttnn, "__file__", "unknown"))
for name in candidates:
    print(f"  {name:12s}: {'YES' if hasattr(ttnn, name) else 'no'}")
print("  get_memory_view:", "YES" if hasattr(ttnn, "get_memory_view") else "no")
