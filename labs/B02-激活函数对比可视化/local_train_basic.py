#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""local_train_basic.py —— 学生**本地**训练产物 → 统一 ``model.pt`` 导出工具。

本文件由 ``开发工具/implement_basic.py`` 复制到 ``student/``；供**学生自己**在本机运行，
**不是**服务器评测器（平台 / 主代理不运行它）。它只做「把本机训练得到的权重打包成平台
可加载的容器」，不做任何评测、不打分。

用法（在 ``student/`` 目录内，先运行 ``student.py`` 产生 ``results/``）：

    python local_train_basic.py --problem B01 --out ../submission/model.pt

支持的基础题与产物：见下表（``--list`` 可打印）。导出的容器格式与平台
``checkpoints.py`` 一致：

* 单模型 / 带 metadata：``{"format": "state-dict-v1", "state_dict": {...}, "metadata": {...}}``
* 多模型：``{"format": "models-v1", "models": {name: state_dict, ...}}``
* Q 表：``{"format": "tensor-v1", "tensors": {"q_table": Tensor}}``

绝不使用 ``weights_only=False``；不反序列化整 ``nn.Module``。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# 每题产物 -> 导出规格（与 开发工具/implement_basic.py 的 EXPORT_SPEC 对应）。
SPECS = {
    "B01": {"kind": "single", "input": "model.pth"},
    "B03": {"kind": "single", "input": "model.pth"},
    "B05": {"kind": "single", "input": "model.pth"},
    "B06": {"kind": "lstm", "input": "lstm_model.pth"},
    "B07": {"kind": "models", "names": {"G": "generator.pth", "D": "discriminator.pth"}},
    "B08": {"kind": "models", "names": {
        "vanilla_G": "Vanilla_generator.pth", "vanilla_D": "Vanilla_discriminator.pth",
        "smoothing_G": "Label Smoothing_generator.pth",
        "smoothing_D": "Label Smoothing_discriminator.pth",
        "gp_G": "Gradient Penalty_generator.pth",
        "gp_D": "Gradient Penalty_discriminator.pth"}},
    "B09": {"kind": "qtable", "input": "q_table.npy"},
    "B10": {"kind": "single", "input": "dqn_model.pth"},
    "B11": {"kind": "single", "input": "gcn_model.pth"},
    "B12": {"kind": "tse", "input": "transformer_encoder.pth"},
    "B14": {"kind": "single", "input": "mnist_cnn.pth"},
    "B15": {"kind": "models", "names": {"baseline": "baseline_model.pth",
                                        "augmented": "augmented_model.pth"}},
    "B16": {"kind": "models", "names": {"LeNet": "LeNet.pth",
                                        "AlexNetMini": "AlexNetMini.pth",
                                        "VGGNetMini": "VGGNetMini.pth"}},
    "B17": {"kind": "single", "input": "bert_classifier.pth"},
}


def _torch():
    import torch  # noqa: PLC0415

    return torch


def _load_state(path: Path) -> dict:
    torch = _torch()
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict"):
            if isinstance(obj.get(key), dict):
                return dict(obj[key])
        if obj and all(torch.is_tensor(v) for v in obj.values()):
            return dict(obj)
    raise SystemExit(f"{path} 不是可识别的 state_dict（请用 student.py 重新训练保存）")


def _build_wrapper(problem: str, spec: dict, results_dir: Path) -> dict:
    kind = spec["kind"]
    if kind == "single":
        state = _load_state(results_dir / spec["input"])
        return {"format": "state-dict-v1", "state_dict": state}

    if kind == "models":
        models = {}
        for name, fname in spec["names"].items():
            models[name] = _load_state(results_dir / fname)
        return {"format": "models-v1", "models": models}

    if kind == "qtable":
        import numpy as np  # noqa: PLC0415
        arr = np.load(results_dir / spec["input"])
        tensor = _torch().from_numpy(np.ascontiguousarray(arr))
        return {"format": "tensor-v1", "tensors": {"q_table": tensor}}

    if kind == "lstm":
        torch = _torch()
        obj = torch.load(results_dir / spec["input"], map_location="cpu",
                         weights_only=True)
        if not isinstance(obj, dict) or "model_state_dict" not in obj:
            raise SystemExit(f"{spec['input']} 应为含 model_state_dict / char_to_idx / idx_to_char 的字典")
        metadata = {}
        if isinstance(obj.get("char_to_idx"), dict):
            metadata["char_to_idx"] = dict(obj["char_to_idx"])
        if isinstance(obj.get("idx_to_char"), dict):
            metadata["idx_to_char"] = {int(k): v for k, v in obj["idx_to_char"].items()}
        if not metadata:
            raise SystemExit("缺少 char_to_idx / idx_to_char：无法保证词表与权重一致")
        return {"format": "state-dict-v1", "state_dict": dict(obj["model_state_dict"]),
                "metadata": metadata}

    if kind == "tse":
        state = _load_state(results_dir / spec["input"])
        vocab = _build_vocab()
        meta = {"vocab": vocab}
        return {"format": "state-dict-v1", "state_dict": state, "metadata": meta}

    raise SystemExit(f"未知导出类型: {kind}")


def _build_vocab() -> dict:
    """从本地 dataset 训练集构建词表（与平台 canonical 词表一致）。"""
    try:
        import dataset  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"无法 import dataset（请在 student/ 目录运行）：{exc}") from exc
    try:
        _, _, vocab = dataset.load_data()
        return vocab
    except Exception:  # noqa: BLE001
        return dataset.build_vocab(_read_train_texts())


def _read_train_texts():
    import pandas as pd  # noqa: PLC0415
    df = pd.read_csv("data/AGNews/train.csv")
    return df["text"].tolist()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="本地导出统一 model.pt（供学生运行）")
    ap.add_argument("--problem", required=False, help="题目 ID，如 B01")
    ap.add_argument("--results-dir", default="results", help="本机训练产物目录（默认 results）")
    ap.add_argument("--out", default="model.pt", help="输出 .pt 路径")
    ap.add_argument("--list", action="store_true", help="打印各题产物规格")
    args = ap.parse_args(argv)

    if args.list or not args.problem:
        print(json.dumps(SPECS, ensure_ascii=False, indent=2))
        return 0

    pid = args.problem.strip()
    if pid not in SPECS:
        raise SystemExit(f"未知题目 {pid}（本工具仅支持基础题导出）")

    results_dir = Path(args.results_dir)
    wrapper = _build_wrapper(pid, SPECS[pid], results_dir)
    torch = _torch()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(wrapper, out)
    fmt = wrapper["format"]
    print(f"已导出 {pid}: {out}  (format={fmt})")
    print("请把该文件放到 submission/model.pt，与 student.py 一起提交。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
