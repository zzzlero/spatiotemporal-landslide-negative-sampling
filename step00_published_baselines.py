
"""Build LWP-ST-adapt and HCS-adapt training packages from frozen train-only inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
from step00_baseline import attach_rain

from published_sampling_core import (
    GRID_COL,
    LABEL_COL,
    TIME_COL,
    assemble_training_package,
    assign_hcs_background_codes,
    fit_hcs_background_prior,
    reduce_hcs_native_pool,
    parse_rain_date_from_filename,
    sample_hcs_native_pool,
    sample_lwp_st_adapt,
    validate_negative_controls,
)


TRAIN_POSITIVE = MASTER_POSITIVE = STATIC_XLSX = PUBLIC_MASK = RAIN_DIR = RESULTS = None

METHODS = ("LWP_ST_ADAPT", "HCS_ADAPT")
METHOD_NAMES = {
    "LWP_ST_ADAPT": "LWP-ST-adapt（Xiong et al., 2024）",
    "HCS_ADAPT": "HCS-adapt（Zhang et al., 2026；不含目标日密度比校正）",
}
NUMERIC_PRIOR = (
    "年平均NDVI", "TWI", "平均高程", "平均坡度", "距河流距离", "距道路距离", "距断层距离", "河网密度", "年均降雨",
)
CATEGORICAL_PRIOR = (
    "地貌类型", "土地利用编码", "土壤二级分类编码", "地质岩性一级分类编码", "植被类型", "平均坡向_等级",
)


def clean_id(value: object) -> str:
    text = str(value).replace("\ufeff", "").strip()
    text = re.sub(r"(?i)^grid[_-]?", "", text)
    return text[:-2] if text.endswith(".0") and text[:-2].isdigit() else text


def read_csv_auto(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "cp936"):
        try:
            frame = pd.read_csv(path, encoding=encoding, low_memory=False)
            frame.columns = [str(value).replace("\ufeff", "").strip() for value in frame.columns]
            return frame
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"cannot decode CSV: {path}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dates_with_complete_r7d() -> set[pd.Timestamp]:
    if not RAIN_DIR.exists():
        raise FileNotFoundError(RAIN_DIR)
    dates: set[pd.Timestamp] = set()
    for path in RAIN_DIR.rglob("*.tif"):
        try:
            dates.add(parse_rain_date_from_filename(path.name))
        except ValueError:
            continue
    complete = {
        day for day in dates
        if all(day - pd.Timedelta(days=offset) in dates for offset in range(7))
    }
    if not complete:
        raise RuntimeError("no dates with complete seven-day rainfall were found")
    return complete


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, set[tuple[str, pd.Timestamp]], set[str], set[str], pd.Series, dict]:
    for path in (TRAIN_POSITIVE, MASTER_POSITIVE, STATIC_XLSX, PUBLIC_MASK):
        if not path.exists():
            raise FileNotFoundError(path)
    positives = read_csv_auto(TRAIN_POSITIVE)
    positives[GRID_COL] = positives[GRID_COL].map(clean_id)
    positives[TIME_COL] = pd.to_datetime(positives[TIME_COL], errors="raise").dt.normalize()
    positives[LABEL_COL] = 1
    if len(positives) != 607:
        raise ValueError(f"fixed train positive count mismatch: {len(positives)}")

    master = read_csv_auto(MASTER_POSITIVE)
    master[GRID_COL] = master[GRID_COL].map(clean_id)
    master[TIME_COL] = pd.to_datetime(master[TIME_COL], errors="raise").dt.normalize()
    if LABEL_COL in master.columns:
        master = master.loc[pd.to_numeric(master[LABEL_COL], errors="coerce").eq(1)]
    known_pairs = set(zip(master[GRID_COL], master[TIME_COL]))
    known_grids = set(master[GRID_COL].astype(str))

    public = read_csv_auto(PUBLIC_MASK)
    public_ids = {clean_id(value) for value in public[GRID_COL]}
    static = (pd.read_csv(STATIC_XLSX, encoding="utf-8-sig", low_memory=False)
              if STATIC_XLSX.suffix.lower() == ".csv" else pd.read_excel(STATIC_XLSX))
    static.columns = [str(value).replace("\ufeff", "").strip() for value in static.columns]
    static[GRID_COL] = static[GRID_COL].map(clean_id)
    static = static.loc[
        pd.to_numeric(static["is_valid_for_modeling"], errors="coerce").eq(1)
        & ~static[GRID_COL].isin(public_ids)
    ].drop_duplicates(GRID_COL, keep="first").copy()
    required_static = {GRID_COL, "rep_x_m", "rep_y_m", "曲率", *NUMERIC_PRIOR, *CATEGORICAL_PRIOR}
    missing = required_static - set(static.columns)
    if missing:
        raise KeyError(f"static grid table missing columns: {sorted(missing)}")

    rain_col = "近3日累计降雨"
    if rain_col not in positives.columns:
        raise KeyError(f"train positives missing {rain_col}")
    date_r3 = pd.to_numeric(positives[rain_col], errors="coerce").groupby(positives[TIME_COL]).median().dropna().sort_index()
    hashes = {str(path): sha256(path) for path in (TRAIN_POSITIVE, MASTER_POSITIVE, STATIC_XLSX, PUBLIC_MASK)}
    return positives, static, known_pairs, known_grids, public_ids, date_r3, hashes


def add_static_geometry(positives: pd.DataFrame, static: pd.DataFrame) -> pd.DataFrame:
    geometry = static[[GRID_COL, "rep_x_m", "rep_y_m", "rep_lon", "rep_lat"]].drop_duplicates(GRID_COL)
    out = positives.drop(columns=[column for column in ("rep_x_m", "rep_y_m", "rep_lon", "rep_lat") if column in positives.columns]).merge(
        geometry, on=GRID_COL, how="left", validate="many_to_one"
    )
    if {"经度", "纬度"}.issubset(out.columns):
        longitude = pd.to_numeric(out["经度"], errors="coerce")
        latitude = pd.to_numeric(out["纬度"], errors="coerce")
        rep_lon = pd.to_numeric(out["rep_lon"], errors="coerce")
        rep_lat = pd.to_numeric(out["rep_lat"], errors="coerce")
        valid = longitude.notna() & latitude.notna() & rep_lon.notna() & rep_lat.notna()
        if valid.any():
            mean_lat_rad = ((latitude.loc[valid] + rep_lat.loc[valid]) / 2.0).map(math.radians)
            dx_m = (longitude.loc[valid] - rep_lon.loc[valid]) * 111_320.0 * mean_lat_rad.map(math.cos)
            dy_m = (latitude.loc[valid] - rep_lat.loc[valid]) * 110_540.0
            out.loc[valid, "rep_x_m"] = pd.to_numeric(out.loc[valid, "rep_x_m"], errors="coerce") + dx_m
            out.loc[valid, "rep_y_m"] = pd.to_numeric(out.loc[valid, "rep_y_m"], errors="coerce") + dy_m
            out["anchor_coordinate_source"] = "grid_representative_point"
            out.loc[valid, "anchor_coordinate_source"] = "inventory_point_local_metric_offset"
    if out[["rep_x_m", "rep_y_m"]].isna().any().any():
        raise ValueError("positive grid geometry is incomplete")
    return out


def build_lwp(
    positives: pd.DataFrame,
    static: pd.DataFrame,
    known_pairs: set[tuple[str, pd.Timestamp]],
    known_grids: set[str],
    public_ids: set[str],
) -> tuple[pd.DataFrame, dict]:
    available_dates = load_dates_with_complete_r7d()
    positive_geo = add_static_geometry(positives, static)
    negatives = sample_lwp_st_adapt(
        positive_geo,
        static[[GRID_COL, "rep_x_m", "rep_y_m"]],
        known_positive_pairs=known_pairs,
        known_positive_grids=known_grids,
        public_grid_ids=public_ids,
        available_dates=available_dates,
        seed=2024,
    )
    negative_audit = validate_negative_controls(
        negatives,
        known_pairs,
        public_ids,
        allow_duplicate_pairs=True,
    )
    package, audit = assemble_training_package(positives, negatives, method="LWP_ST_ADAPT")
    audit.update(negative_audit)
    audit["lwp_month_counts"] = negatives["lwp_months"].value_counts().sort_index().to_dict()
    audit["lwp_direction_counts"] = negatives["lwp_direction"].value_counts().to_dict()
    return package, audit


def build_hcs(
    positives: pd.DataFrame,
    static: pd.DataFrame,
    known_pairs: set[tuple[str, pd.Timestamp]],
    known_grids: set[str],
    public_ids: set[str],
    date_r3: pd.Series,
) -> tuple[pd.DataFrame, dict]:
    domain, code_edges = assign_hcs_background_codes(
        static,
        source_columns={"g_elev": "平均高程", "g_plan": "曲率", "g_twi": "TWI", "g_road": "距道路距离"},
    )
    domain, prior_audit = fit_hcs_background_prior(
        domain,
        positive_grid_ids=set(positives[GRID_COL]),
        numeric_cols=NUMERIC_PRIOR,
        categorical_cols=CATEGORICAL_PRIOR,
        seed=2024,
    )
    positive_hcs = add_static_geometry(positives, domain)
    positive_hcs = positive_hcs.merge(
        domain[[GRID_COL, "g_elev", "g_plan", "g_twi", "g_road"]],
        on=GRID_COL,
        how="left",
        validate="many_to_one",
    )
    candidate_cols = [GRID_COL, "rep_x_m", "rep_y_m", "hcs_B", "hcs_level", "g_elev", "g_plan", "g_twi", "g_road"]
    candidates = domain.loc[~domain[GRID_COL].isin(known_grids | public_ids), candidate_cols].copy()
    native, native_audit = sample_hcs_native_pool(
        positive_hcs,
        candidates,
        date_r3=date_r3,
        known_positive_pairs=known_pairs,
        seed=2024,
    )
    negatives = reduce_hcs_native_pool(native, negative_budget=3 * len(positives), seed=2024)
    negative_audit = validate_negative_controls(
        negatives,
        known_pairs,
        public_ids,
        allow_duplicate_pairs=True,
    )
    package, audit = assemble_training_package(positives, negatives, method="HCS_ADAPT")
    audit.update(negative_audit)
    audit["native_pool_role_counts"] = native["sampling_role"].value_counts().to_dict()
    audit["native_sampling_audit"] = native_audit
    audit["background_prior_audit"] = prior_audit
    audit["background_code_edges"] = code_edges
    audit["curvature_proxy"] = "曲率 used because full-domain table lacks 平面曲率"
    audit["density_ratio_adjustment"] = "not applied; incompatible with one frozen model across multiple target dates"
    return package, audit


def write_method(method: str, package: pd.DataFrame, audit: dict, hashes: dict, static: pd.DataFrame) -> None:
    output = RESULTS / method
    output.mkdir(parents=True, exist_ok=False)
    package.to_csv(output / "训练集_正负样本.csv", index=False, encoding="utf-8-sig")
    columns = [*NUMERIC_PRIOR, *CATEGORICAL_PRIOR]
    features = static[[GRID_COL, *columns]].copy()
    features[GRID_COL] = features[GRID_COL].map(clean_id)
    enriched = package.drop(columns=columns, errors="ignore").merge(
        features, on=GRID_COL, how="left", validate="many_to_one")
    if enriched[columns].isna().all(axis=1).any():
        raise ValueError("Some samples lack static features")
    locations = static[[GRID_COL, "rep_lon", "rep_lat"]].copy()
    locations[GRID_COL] = locations[GRID_COL].map(clean_id)
    enriched = enriched.drop(columns=["rep_lon", "rep_lat"], errors="ignore").merge(locations, on=GRID_COL, how="left", validate="many_to_one")
    for column, fallback in (("经度", "rep_lon"), ("纬度", "rep_lat")):
        if column not in enriched:
            enriched[column] = enriched[fallback]
        else:
            enriched[column] = pd.to_numeric(enriched[column], errors="coerce").fillna(enriched[fallback])
    enriched = enriched.drop(columns=["rep_lon", "rep_lat"])
    enriched = attach_rain(enriched, RAIN_DIR)
    enriched.to_csv(output / "训练集_正负样本_带静态特征_带降雨.csv", index=False, encoding="utf-8-sig")
    package.loc[pd.to_numeric(package[LABEL_COL], errors="raise").eq(0)].to_csv(
        output / "负样本溯源明细.csv", index=False, encoding="utf-8-sig"
    )
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method_variant": method,
        "method_name": METHOD_NAMES[method],
        "sampling_seed": 2024,
        "input_sha256": hashes,
        "audit": audit,
    }
    with (output / "采样关系审计.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)


def main() -> None:
    parser = argparse.ArgumentParser()
    global TRAIN_POSITIVE, MASTER_POSITIVE, STATIC_XLSX, PUBLIC_MASK, RAIN_DIR, RESULTS
    for name in ("train-positive", "master-positive", "static-table", "public-mask", "rain-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    TRAIN_POSITIVE, MASTER_POSITIVE, STATIC_XLSX = args.train_positive, args.master_positive, args.static_table
    PUBLIC_MASK, RAIN_DIR, RESULTS = args.public_mask, args.rain_dir, args.output_dir
    if not args.check_only:
        RESULTS.mkdir(parents=True, exist_ok=False)
    positives, static, known_pairs, known_grids, public_ids, date_r3, hashes = load_inputs()
    reports = {}
    for method in args.methods:
        if method == "LWP_ST_ADAPT":
            package, audit = build_lwp(positives, static, known_pairs, known_grids, public_ids)
        else:
            package, audit = build_hcs(positives, static, known_pairs, known_grids, public_ids, date_r3)
        reports[method] = audit
        print(f"[PASS] {method}: P={audit['positive_count']} N={audit['negative_count']} roles={audit['negative_role_counts']}")
        if not args.check_only:
            write_method(method, package, audit, hashes, static)
    if not args.check_only:
        RESULTS.mkdir(parents=True, exist_ok=True)
        with (RESULTS / "01_build_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(reports, handle, ensure_ascii=False, indent=2, default=str)


if __name__ == "__main__":
    main()
