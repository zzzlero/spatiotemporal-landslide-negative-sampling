import argparse
import random
import re
from pathlib import Path
from typing import Iterable, Mapping
import numpy as np
import pandas as pd
from step02_type2 import RainfallHistorySampler

UNIQUE_ID_COL = "unique_id"
TIME_COL = "滑坡发生时间"
LABEL_COL = "有无滑坡"
LONGITUDE_COL = "经度"
LATITUDE_COL = "纬度"
SAMPLE_TYPE_COL = "样本类型"
NEG_TYPE_COL = "负样本类别"
DATASET_COL = "dataset"
SAMPLE_ID_COL = "sample_id"
TYPE1_NAME = "Type1_SameGrid_DiffTime"
TYPE2_NAME = "Type2_BufferOut_RandomGrid"
FLOOD_SEASON_MONTHS = (4, 5, 6, 7, 8, 9)
ABLATION_TYPE = "G0"

def clean_id(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).replace("\ufeff", "").replace("ï»¿", "").strip()
    if text.lower().startswith("grid_"):
        text = text[5:].strip()
    try:
        numeric = float(text)
        if np.isfinite(numeric) and abs(numeric - int(numeric)) < 1e-9 and re.fullmatch(r"-?\d+(\.0+)?", text):
            text = str(int(numeric))
    except Exception:
        pass
    return text

def clean_time(value) -> pd.Timestamp:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return pd.NaT
    return pd.Timestamp(parsed).normalize()

def normalize_core_columns(frame: pd.DataFrame, label: str, require_xy: bool = False) -> pd.DataFrame:
    out = frame.copy()
    if UNIQUE_ID_COL not in out.columns:
        lower = {str(c).lower(): c for c in out.columns}
        source = lower.get("unique_id") or lower.get("grid_id") or lower.get("gridid")
        if source is None:
            raise KeyError(f"{label}缺少{UNIQUE_ID_COL}/grid_id")
        out = out.rename(columns={source: UNIQUE_ID_COL})
    if TIME_COL not in out.columns:
        raise KeyError(f"{label}缺少时间字段：{TIME_COL}")
    out[UNIQUE_ID_COL] = out[UNIQUE_ID_COL].apply(clean_id)
    out[TIME_COL] = out[TIME_COL].apply(clean_time)
    bad = out[UNIQUE_ID_COL].eq("") | out[TIME_COL].isna()
    if bad.any():
        raise ValueError(f"{label}存在非法网格或日期，rows={int(bad.sum())}")
    if require_xy:
        missing = [c for c in (LONGITUDE_COL, LATITUDE_COL) if c not in out.columns]
        if missing:
            raise KeyError(f"{label}缺少坐标字段：{missing}")
        out[LONGITUDE_COL] = pd.to_numeric(out[LONGITUDE_COL], errors="coerce")
        out[LATITUDE_COL] = pd.to_numeric(out[LATITUDE_COL], errors="coerce")
        if out[[LONGITUDE_COL, LATITUDE_COL]].isna().any(axis=1).any():
            raise ValueError(f"{label}存在无法解析的经纬度。")
    return out.reset_index(drop=True)

def bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.isin({"1", "true", "yes", "y", "是"})

def generate_sample_id(index: int, row: Mapping, dataset_name: str) -> str:
    uid = clean_id(row.get(UNIQUE_ID_COL, "")).replace("/", "_sl_").replace("\\", "_bs_")
    date = clean_time(row.get(TIME_COL))
    date_text = date.strftime("%Y-%m-%d") if pd.notna(date) else "NaT"
    sample_type = str(row.get(SAMPLE_TYPE_COL, "Sample"))
    neg_type = str(row.get(NEG_TYPE_COL, ""))
    compact = "".join(c for c in neg_type if c.isalnum() or c in "_-")[:30]
    return f"{dataset_name}_{sample_type}_{compact}_{index:05d}_U{uid}_{date_text}"

def in_process_window(value: pd.Timestamp, process_start: pd.Timestamp, process_end: pd.Timestamp) -> bool:
    return bool(process_start <= pd.Timestamp(value).normalize() <= process_end)

def choose_negative_time_baseline(
    exclude_times: Iterable,
    start_year: int,
    end_year: int,
    rng: random.Random,
    process_start: pd.Timestamp,
    process_end: pd.Timestamp,
    max_attempts: int = 5000,
) -> pd.Timestamp:
    """基准Type1随机汛期日期；只增加正样本与事件过程防泄漏约束。"""
    excluded = {clean_time(value) for value in exclude_times}
    excluded.discard(pd.NaT)
    for _ in range(max_attempts):
        year = rng.randint(int(start_year), int(end_year))
        month = rng.choice(FLOOD_SEASON_MONTHS)
        day = rng.randint(1, 28)
        candidate = pd.Timestamp(year=year, month=month, day=day)
        if candidate not in excluded and not in_process_window(candidate, process_start, process_end):
            return candidate
    for year in range(int(start_year), int(end_year) + 1):
        for month in FLOOD_SEASON_MONTHS:
            for day in range(1, 29):
                candidate = pd.Timestamp(year=year, month=month, day=day)
                if candidate not in excluded and not in_process_window(candidate, process_start, process_end):
                    return candidate
    raise RuntimeError("无法生成满足排除规则的Type1日期。")

def choose_random_flood_dates(
    count: int,
    start_year: int,
    end_year: int,
    rng: random.Random,
    process_start: pd.Timestamp,
    process_end: pd.Timestamp,
) -> list[pd.Timestamp]:
    values: list[pd.Timestamp] = []
    while len(values) < count:
        year = rng.randint(int(start_year), int(end_year))
        month = rng.choice(FLOOD_SEASON_MONTHS)
        day = rng.randint(1, 28)
        candidate = pd.Timestamp(year=year, month=month, day=day)
        if not in_process_window(candidate, process_start, process_end):
            values.append(candidate)
    return values

def select_train_type2_pool(partition: pd.DataFrame, excluded_grid_ids: set[str]) -> pd.DataFrame:
    required = {UNIQUE_ID_COL, "type2_pool_split", "safe_for_type2", LONGITUDE_COL, LATITUDE_COL}
    missing = sorted(required - set(partition.columns))
    if missing:
        raise KeyError(f"type2_grid_partition.csv缺少字段：{missing}")
    work = partition.copy()
    work[UNIQUE_ID_COL] = work[UNIQUE_ID_COL].apply(clean_id)
    safe = bool_series(work["safe_for_type2"])
    split = work["type2_pool_split"].astype(str).str.strip().str.lower().eq("train")
    excluded = work[UNIQUE_ID_COL].isin({clean_id(x) for x in excluded_grid_ids})
    selected = work.loc[safe & split & (~excluded)].copy()
    selected = selected.loc[selected[UNIQUE_ID_COL].ne("")].drop_duplicates(UNIQUE_ID_COL, keep="first")
    selected[LONGITUDE_COL] = pd.to_numeric(selected[LONGITUDE_COL], errors="coerce")
    selected[LATITUDE_COL] = pd.to_numeric(selected[LATITUDE_COL], errors="coerce")
    selected = selected.dropna(subset=[LONGITUDE_COL, LATITUDE_COL]).sort_values(UNIQUE_ID_COL).reset_index(drop=True)
    return selected

def master_positive_date_map(master_positive: pd.DataFrame) -> dict[str, set[pd.Timestamp]]:
    work = normalize_core_columns(master_positive, "完整906条正样本")
    if LABEL_COL in work.columns:
        labels = pd.to_numeric(work[LABEL_COL], errors="coerce")
        work = work.loc[labels.eq(1)].copy()
    return {
        uid: set(group[TIME_COL].tolist())
        for uid, group in work.groupby(UNIQUE_ID_COL, sort=False)
    }

def build_baseline_train_samples(
    train_pos: pd.DataFrame,
    master_positive: pd.DataFrame,
    type2_partition: pd.DataFrame,
    public_eval_grid_ids: set[str],
    ratio_type1: int,
    ratio_type2: int,
    seed: int,
    start_year: int,
    end_year: int,
    process_start: str,
    process_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pos = normalize_core_columns(train_pos, "Train正样本", require_xy=True)
    if LABEL_COL in pos.columns:
        labels = pd.to_numeric(pos[LABEL_COL], errors="coerce")
        if not labels.eq(1).all():
            raise ValueError("Train正样本文件中存在非正样本记录。")

    public_ids = {clean_id(value) for value in public_eval_grid_ids if clean_id(value)}
    positive_public_overlap = sorted(set(pos[UNIQUE_ID_COL]) & public_ids)
    if positive_public_overlap:
        raise ValueError(
            "Train正样本网格与公共评价掩膜重叠，不能继续："
            f"count={len(positive_public_overlap)}, examples={positive_public_overlap[:20]}"
        )

    process_start_ts = pd.Timestamp(process_start).normalize()
    process_end_ts = pd.Timestamp(process_end).normalize()
    rng = random.Random(int(seed))
    np_rng = np.random.default_rng(int(seed))
    date_map = master_positive_date_map(master_positive)

    positives = pos[[UNIQUE_ID_COL, TIME_COL, LONGITUDE_COL, LATITUDE_COL]].copy().reset_index(drop=True)
    positives[SAMPLE_TYPE_COL] = "正样本"
    positives[NEG_TYPE_COL] = ""
    positives[DATASET_COL] = "Train"
    positives[LABEL_COL] = 1
    positives["source_positive_row_index"] = np.arange(len(positives), dtype=int)

    type1_rows: list[dict] = []
    type1_details: list[dict] = []
    generated_by_grid: dict[str, set[pd.Timestamp]] = {
        uid: set(times) for uid, times in date_map.items()
    }
    for round_index in range(int(ratio_type1)):
        for pos_index, row in positives.iterrows():
            uid = clean_id(row[UNIQUE_ID_COL])
            excluded = generated_by_grid.setdefault(uid, set())
            selected_time = choose_negative_time_baseline(
                exclude_times=excluded,
                start_year=start_year,
                end_year=end_year,
                rng=rng,
                process_start=process_start_ts,
                process_end=process_end_ts,
            )
            excluded.add(selected_time)
            type1_rows.append(
                {
                    UNIQUE_ID_COL: uid,
                    TIME_COL: selected_time,
                    LONGITUDE_COL: row[LONGITUDE_COL],
                    LATITUDE_COL: row[LATITUDE_COL],
                    SAMPLE_TYPE_COL: "负样本",
                    NEG_TYPE_COL: TYPE1_NAME,
                    DATASET_COL: "Train",
                    LABEL_COL: 0,
                    "source_positive_row_index": int(pos_index),
                }
            )
            type1_details.append(
                {
                    "dataset": "Train",
                    "pair_round": round_index + 1,
                    "source_positive_row_index": int(pos_index),
                    UNIQUE_ID_COL: uid,
                    "source_positive_time": row[TIME_COL],
                    "selected_neg_time": selected_time,
                    "master_positive_date_count_for_grid": len(date_map.get(uid, set())),
                }
            )
    type1 = pd.DataFrame(type1_rows)
    type1_detail = pd.DataFrame(type1_details)

    safe_pool = select_train_type2_pool(type2_partition, excluded_grid_ids=public_ids)
    type2_count = len(positives) * int(ratio_type2)
    if type2_count > len(safe_pool):
        raise ValueError(
            f"Train Type2安全池不足：required={type2_count}, available={len(safe_pool)}。"
            "本版禁止放回抽样。"
        )
    selected_indices = np_rng.choice(len(safe_pool), size=type2_count, replace=False)
    selected_pool = safe_pool.iloc[selected_indices].reset_index(drop=True)
    selected_dates = choose_random_flood_dates(
        count=type2_count,
        start_year=start_year,
        end_year=end_year,
        rng=rng,
        process_start=process_start_ts,
        process_end=process_end_ts,
    )
    type2_base_columns = [UNIQUE_ID_COL, LONGITUDE_COL, LATITUDE_COL]
    type2 = selected_pool[type2_base_columns].copy()
    type2[TIME_COL] = selected_dates
    type2[SAMPLE_TYPE_COL] = "负样本"
    type2[NEG_TYPE_COL] = TYPE2_NAME
    type2[DATASET_COL] = "Train"
    type2[LABEL_COL] = 0
    for diagnostic in (
        "type2_pool_split", "type2_pool_hash_fraction", "type2_partition_seed",
        "type2_boundary_geometry_area_m2", "type2_boundary_area_ratio",
        "type2_boundary_ratio_source", "type2_boundary_reference_area_m2",
        "type2_boundary_keep", "type2_boundary_filter_reason", "safe_for_type2",
    ):
        if diagnostic in selected_pool.columns:
            type2[diagnostic] = selected_pool[diagnostic].values
    type2_detail = type2.copy()
    type2_detail.insert(0, "selection_order", np.arange(1, len(type2_detail) + 1, dtype=int))
    type2_detail["source"] = "fixed_type2_partition_train_pool_random_without_replacement"
    type2_detail["public_eval_grid_mask_excluded"] = True

    result = pd.concat([positives, type1, type2], ignore_index=True, sort=False)
    result[TIME_COL] = pd.to_datetime(result[TIME_COL]).dt.normalize()
    duplicate_negative = result.loc[pd.to_numeric(result[LABEL_COL], errors="coerce").eq(0)].duplicated(
        [UNIQUE_ID_COL, TIME_COL], keep=False
    )
    if duplicate_negative.any():
        raise RuntimeError("Train负样本出现重复grid-date。")
    return result, type1_detail, type2_detail

def merge_static_features(samples: pd.DataFrame, static_features: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    work = samples.copy().reset_index(drop=True)
    protected = {
        UNIQUE_ID_COL, TIME_COL, LONGITUDE_COL, LATITUDE_COL, SAMPLE_TYPE_COL, NEG_TYPE_COL,
        DATASET_COL, LABEL_COL, SAMPLE_ID_COL, "ablation_type", "public_eval_version",
    }
    static = static_features.copy()
    feature_columns = [column for column in static.columns if column != UNIQUE_ID_COL and column not in protected]
    static = static[[UNIQUE_ID_COL, *feature_columns]].copy()
    existing_feature_columns = [column for column in feature_columns if column in work.columns]
    if existing_feature_columns:
        work = work.drop(columns=existing_feature_columns)
    final = work.merge(static, on=UNIQUE_ID_COL, how="left", validate="many_to_one")
    final[DATASET_COL] = dataset_name
    final["ablation_type"] = ABLATION_TYPE
    final[SAMPLE_ID_COL] = [
        generate_sample_id(index, row, dataset_name)
        for index, row in final.iterrows()
    ]
    return final

def read_table(path):
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, dtype={UNIQUE_ID_COL: str})
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding, dtype={UNIQUE_ID_COL: str}, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise UnicodeError(f"Cannot decode {path}")


def attach_rain(frame, rain_dir):
    sampler = RainfallHistorySampler(rain_dir)
    out = frame.reset_index(drop=True).copy()
    lon = out[LONGITUDE_COL].to_numpy(float)
    lat = out[LATITUDE_COL].to_numpy(float)
    for offset in range(7):
        column = "当日降雨" if offset == 0 else f"前{offset}日降雨"
        values = np.full(len(out), np.nan)
        days = pd.to_datetime(out[TIME_COL]).dt.normalize() - pd.Timedelta(days=offset)
        for day, idx in days.groupby(days).groups.items():
            idx = np.asarray(idx, dtype=int)
            values[idx] = sampler._sample_day_array(day, lon[idx], lat[idx])
        out[column] = values
    if out[[c for c in out if c == "当日降雨" or re.fullmatch(r"前[1-6]日降雨", c)]].isna().any().any():
        raise ValueError("Missing daily rainfall; check raster coverage")
    return out


def main():
    parser = argparse.ArgumentParser()
    for name in ("train-positive", "master-positive", "partition", "public-mask", "static-table", "rain-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-year", type=int, default=1998)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--process-start", default="2022-05-27")
    parser.add_argument("--process-end", default="2022-06-20")
    args = parser.parse_args()
    pos, master, partition, mask, static = [read_table(getattr(args, key)) for key in
        ("train_positive", "master_positive", "partition", "public_mask", "static_table")]
    static[UNIQUE_ID_COL] = static[UNIQUE_ID_COL].map(clean_id)
    result, t1, t2 = build_baseline_train_samples(pos, master, partition,
        set(mask[UNIQUE_ID_COL].map(clean_id)), 1, 2, args.seed, args.start_year,
        args.end_year, args.process_start, args.process_end)
    result = merge_static_features(result, static, "Train")
    result = attach_rain(result, args.rain_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, frame in (("G0_train.csv", result), ("type1_audit.csv", t1), ("type2_audit.csv", t2)):
        frame.to_csv(args.output_dir / name, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
