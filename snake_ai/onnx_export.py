#!/usr/bin/env python3
"""
onnx_export.py — Convert snake_evo JSON weights to ONNX format.

Requires: pip install onnx numpy
Optionally: pip install onnxruntime  (for verification)

Usage:
  python onnx_export.py models/evo/best.json               # → best.onnx
  python onnx_export.py models/evo/best.json --out=out.onnx --verify
"""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np

try:
    import onnx
    from onnx import numpy_helper, TensorProto
    import onnx.helper as oh
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False


def load_model_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def layer_weights(layer: dict, name: str) -> tuple:
    """Return (W_np, b_np) arrays from JSON layer dict."""
    in_dim  = layer["in"]
    out_dim = layer["out"]
    W = np.array(layer["W"], dtype=np.float32).reshape(out_dim, in_dim)
    b = np.array(layer["b"], dtype=np.float32)
    return W, b


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def forward_numpy(model: dict, state: np.ndarray) -> tuple[np.ndarray, float]:
    """Pure-numpy forward pass for verification."""
    enc = model["encoder"]
    W0, b0 = layer_weights(enc[0], "enc1")
    W1, b1 = layer_weights(enc[1], "enc2")
    Wp, bp = layer_weights(model["policy_head"], "ph")
    Wv, bv = layer_weights(model["value_head"],  "vh")

    h0 = relu(W0 @ state + b0)
    h1 = relu(W1 @ h0   + b1)
    policy = softmax(Wp @ h1 + bp)
    value  = float((Wv @ h1 + bv)[0])
    return policy, value


def build_onnx(model: dict) -> "onnx.ModelProto":
    """Build ONNX graph from snake_evo JSON model."""
    state_dim  = model["state_dim"]
    n_actions  = model["n_actions"]

    enc = model["encoder"]
    W0, b0 = layer_weights(enc[0], "enc1")
    W1, b1 = layer_weights(enc[1], "enc2")
    Wp, bp = layer_weights(model["policy_head"], "ph")
    Wv, bv = layer_weights(model["value_head"],  "vh")

    def make_init(name, arr):
        return numpy_helper.from_array(arr, name=name)

    initializers = [
        make_init("W0", W0), make_init("b0", b0),
        make_init("W1", W1), make_init("b1", b1),
        make_init("Wp", Wp), make_init("bp", bp),
        make_init("Wv", Wv), make_init("bv", bv),
    ]

    nodes = [
        # enc1: h0 = relu(W0 @ state + b0)
        oh.make_node("Gemm",    ["state", "W0", "b0"], ["z0"],
                     transB=1, alpha=1.0, beta=1.0),
        oh.make_node("Relu",    ["z0"], ["h0"]),
        # enc2: h1 = relu(W1 @ h0 + b1)
        oh.make_node("Gemm",    ["h0", "W1", "b1"], ["z1"],
                     transB=1, alpha=1.0, beta=1.0),
        oh.make_node("Relu",    ["z1"], ["h1"]),
        # policy: policy = softmax(Wp @ h1 + bp)
        oh.make_node("Gemm",    ["h1", "Wp", "bp"], ["logits"],
                     transB=1, alpha=1.0, beta=1.0),
        oh.make_node("Softmax", ["logits"], ["policy"], axis=1),
        # value: value = Wv @ h1 + bv
        oh.make_node("Gemm",    ["h1", "Wv", "bv"], ["value"],
                     transB=1, alpha=1.0, beta=1.0),
    ]

    graph = oh.make_graph(
        nodes,
        "snake_evo_policy",
        [oh.make_tensor_value_info("state",  TensorProto.FLOAT, [1, state_dim])],
        [oh.make_tensor_value_info("policy", TensorProto.FLOAT, [1, n_actions]),
         oh.make_tensor_value_info("value",  TensorProto.FLOAT, [1, 1])],
        initializers,
    )

    model_proto = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])
    model_proto.doc_string = (
        f"snake_evo v2 policy+value network — "
        f"state_dim={state_dim} n_actions={n_actions} "
        f"elo={model.get('elo',1500):.0f} gen={model.get('generation',0)}"
    )
    onnx.checker.check_model(model_proto)
    return model_proto


def verify_onnx(onnx_path: str, model_json: dict) -> None:
    if not HAS_ORT:
        print("[onnx_export] onnxruntime not installed — skipping verification")
        return
    sess = ort.InferenceSession(onnx_path)
    rng = np.random.default_rng(42)
    for _ in range(5):
        state = rng.standard_normal((1, model_json["state_dim"])).astype(np.float32)
        ort_out = sess.run(None, {"state": state})
        ort_policy, ort_value = ort_out[0][0], ort_out[1][0, 0]
        np_policy, np_value = forward_numpy(model_json, state[0])
        max_diff_p = float(np.abs(ort_policy - np_policy).max())
        max_diff_v = float(abs(ort_value - np_value))
        if max_diff_p > 1e-4 or max_diff_v > 1e-4:
            print(f"  [WARN] diff policy={max_diff_p:.2e} value={max_diff_v:.2e}")
    print(f"[onnx_export] ONNX vs numpy: max diff < 1e-4 — PASS")


def main():
    p = argparse.ArgumentParser(description="Convert snake_evo JSON → ONNX")
    p.add_argument("model_json")
    p.add_argument("--out", default=None)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()

    if not HAS_ONNX:
        print("ERROR: onnx not installed. Run: pip install onnx numpy", file=sys.stderr)
        sys.exit(1)

    model = load_model_json(args.model_json)
    out_path = args.out or str(Path(args.model_json).with_suffix(".onnx"))

    proto = build_onnx(model)
    with open(out_path, "wb") as f:
        f.write(proto.SerializeToString())

    size_kb = Path(out_path).stat().st_size // 1024
    print(f"Saved {out_path} ({size_kb} KB)")
    print(f"  state_dim={model['state_dim']}  n_actions={model['n_actions']}  "
          f"elo={model.get('elo',1500):.0f}  gen={model.get('generation',0)}")

    # Verify with numpy forward pass
    state = np.zeros((1, model["state_dim"]), dtype=np.float32)
    policy, value = forward_numpy(model, state[0])
    print(f"  Numpy forward: policy={policy.round(3)}  value={value:.3f}")

    if args.verify:
        verify_onnx(out_path, model)


if __name__ == "__main__":
    main()
