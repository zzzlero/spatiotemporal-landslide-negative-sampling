from __future__ import annotations

import numpy as np
import pandas as pd


def align_train_sample_weights(sample_ids: pd.DataFrame, weights: pd.DataFrame) -> np.ndarray:
    required_ids = {"sample_id"}
    required_weights = {"sample_id", "train_sample_weight"}
    missing_ids = sorted(required_ids - set(sample_ids.columns))
    missing_weights = sorted(required_weights - set(weights.columns))
    if missing_ids or missing_weights:
        raise KeyError(f"权重对齐字段缺失：sample_ids={missing_ids}, weights={missing_weights}")
    left = sample_ids[["sample_id"]].copy()
    right = weights[["sample_id", "train_sample_weight"]].copy()
    left["sample_id"] = left["sample_id"].astype(str)
    right["sample_id"] = right["sample_id"].astype(str)
    if left["sample_id"].duplicated().any() or right["sample_id"].duplicated().any():
        raise ValueError("sample_id存在重复，无法安全对齐训练权重。")
    merged = left.merge(right, on="sample_id", how="left", validate="one_to_one")
    missing = merged.loc[merged["train_sample_weight"].isna(), "sample_id"].tolist()
    if missing:
        raise ValueError(f"训练权重缺少{len(missing)}个sample_id，例如：{missing[:5]}")
    values = pd.to_numeric(merged["train_sample_weight"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("训练样本权重必须均为有限正数。")
    return values


def load_aligned_train_weight_csv(base_dir: str | object, weight_path: str | object, *, expected_rows: int) -> np.ndarray:
    from pathlib import Path

    base = Path(base_dir)
    source = Path(weight_path)
    ids_path = base / "sample_ids_train.csv"
    if not ids_path.exists() or not source.exists():
        raise FileNotFoundError(f"训练权重或sample_ids_train缺失：ids={ids_path}, weights={source}")
    sample_ids = pd.read_csv(ids_path, encoding="utf-8-sig", dtype={"sample_id": str}, low_memory=False)
    weights = pd.read_csv(source, encoding="utf-8-sig", dtype={"sample_id": str}, low_memory=False)
    values = align_train_sample_weights(sample_ids, weights)
    if len(values) != int(expected_rows):
        raise ValueError(f"训练权重长度与预处理数组不一致：weights={len(values)}, expected={expected_rows}")
    return values
