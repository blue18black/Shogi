"""学習済みモデルをブラウザ用の ONNX に書き出す（web/model.onnx）。

  ../.venv/Scripts/python tools/export.py ../checkpoints/rl10x192/best.pt      （web/ で実行）

重みは半精度（float16）で持ち、読み込むときに Cast で単精度に戻す。計算は単精度のままで、ファイルは半分になる
（onnxruntime-web の CPU 版は半精度の計算に対応していないため、この形にしている）。
書き出したあと、PyTorch と onnxruntime の出力が一致するかを test/reference.json の局面で確かめる。
"""
import argparse
import json
import os
import sys

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

WEB = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(WEB))

from shogi_ai.az.encode import N_PLANES  # noqa: E402
from shogi_ai.az.network import load_model  # noqa: E402


def weights_to_half(model: onnx.ModelProto) -> None:
    """単精度の重みを半精度にし、使う直前に Cast で単精度へ戻すノードを足す。"""
    g = model.graph
    casts, keep = [], []
    for init in g.initializer:
        if init.data_type != onnx.TensorProto.FLOAT or init.name.endswith("_fp16"):
            keep.append(init)
            continue
        arr = numpy_helper.to_array(init)
        half = numpy_helper.from_array(arr.astype(np.float16), init.name + "_fp16")
        keep.append(half)
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=onnx.TensorProto.FLOAT, name="cast_" + init.name))
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="学習済みモデル（.pt）")
    ap.add_argument("--out", default=os.path.join(WEB, "model.onnx"))
    args = ap.parse_args()

    net = load_model(args.model, "cpu").float().eval()
    x = torch.zeros(1, N_PLANES, 9, 9)
    tmp = args.out + ".tmp.onnx"
    torch.onnx.export(net, (x,), tmp, input_names=["x"], output_names=["policy", "value"],
                      dynamic_axes={"x": {0: "batch"}, "policy": {0: "batch"}, "value": {0: "batch"}},
                      opset_version=17, dynamo=False)
    m = onnx.load(tmp)
    os.remove(tmp)
    weights_to_half(m)
    onnx.checker.check_model(m)
    onnx.save(m, args.out)
    print(f"{args.out}  {os.path.getsize(args.out) / 1e6:.1f} MB")

    # 照合: PyTorch（単精度）と onnxruntime（半精度の重み）の出力
    import onnxruntime as ort

    ref = json.load(open(os.path.join(WEB, "test", "reference.json"), encoding="utf-8"))
    planes = np.zeros((len(ref), N_PLANES * 81), np.float32)
    for i, r in enumerate(ref):
        planes[i, r["features"]] = 1
    planes = planes.reshape(-1, N_PLANES, 9, 9)
    with torch.no_grad():
        p0, v0 = (t.numpy() for t in net(torch.from_numpy(planes)))
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    p1, v1 = sess.run(None, {"x": planes})
    w0, w1 = 1 / (1 + np.exp(-v0)), 1 / (1 + np.exp(-v1))
    same = np.mean([np.argmax(np.array(p0[i])[[*r["legal"].values()]]) == np.argmax(np.array(p1[i])[[*r["legal"].values()]])
                    for i, r in enumerate(ref)])
    print(f"照合 {len(ref)} 局面: 勝率の差 最大 {np.abs(w0 - w1).max():.4f}  最善手の一致 {same * 100:.1f}%")
    # ブラウザ側のテスト用に、いくつかの局面の出力を残す
    sample = [{"sfen": r["sfen"], "winrate": float(w1[i]), "best": max(r["legal"], key=lambda u: p1[i][r["legal"][u]])}
              for i, r in enumerate(ref[:40])]
    with open(os.path.join(WEB, "test", "model_reference.json"), "w", encoding="utf-8") as f:
        json.dump({"model": os.path.basename(args.model), "positions": sample}, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
