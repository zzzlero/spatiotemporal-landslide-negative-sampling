import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["年平均NDVI", "年均降雨", "TWI", "平均高程", "平均坡度",
        "距河流距离", "距道路距离", "距断层距离", "河网密度", "地形起伏度"]


def vif_ols(x):
    z = ((x - x.mean()) / x.std(ddof=0)).to_numpy(float)
    values = []
    for j in range(z.shape[1]):
        y = z[:, j]
        design = np.column_stack([np.ones(len(y)), np.delete(z, j, axis=1)])
        residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        values.append(float((y @ y) / (residual @ residual)))
    return pd.Series(values, index=x.columns, name="VIF")


def calculate(area):
    required = {"unique_id", "is_valid_for_modeling", *COLS}
    if required - set(area.columns):
        raise KeyError(f"Missing columns: {required - set(area.columns)}")
    area = area.loc[pd.to_numeric(area.is_valid_for_modeling, errors="coerce").eq(1)].copy()
    ids = area.unique_id.astype("string").str.strip().str.removeprefix("grid_")
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Grid IDs must be unique and nonempty")
    x = area[COLS].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    complete = x.notna().all(axis=1)
    x = x.loc[complete]
    if len(x) <= len(COLS) or (x.nunique() < 2).any():
        raise ValueError("Insufficient complete observations or constant factors")
    corr = x.rank(method="average").corr()
    vif = vif_ols(x)
    retained = x.drop(columns="地形起伏度")
    vif_retained = vif_ols(retained)
    metadata = dict(valid_grids=len(area), complete_grids=len(x),
                    excluded_incomplete=int((~complete).sum()),
                    constructed_negatives_used=False)
    return corr, vif, vif_retained, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--static-table", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.static_table.suffix.lower() == ".csv":
        area = pd.read_csv(args.static_table, encoding="utf-8-sig", dtype={"unique_id": str})
    else:
        area = pd.read_excel(args.static_table, dtype={"unique_id": str})
    corr, vif, retained, metadata = calculate(area)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    corr.to_csv(args.output_dir / "spearman.csv", encoding="utf-8-sig")
    vif.to_csv(args.output_dir / "vif.csv", encoding="utf-8-sig")
    retained.to_csv(args.output_dir / "vif_without_relief.csv", encoding="utf-8-sig")
    (args.output_dir / "audit.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
