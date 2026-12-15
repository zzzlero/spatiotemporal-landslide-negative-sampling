from __future__ import annotations
import os
from pathlib import Path
from metrics import pr_auc

from typing import Tuple
import numpy as np
import pandas as pd

def select_precise_event_pool(events: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    required = {'event_date', 'positive_grid_count'}
    missing = sorted(required - set(events.columns))
    if missing:
        raise KeyError(f'event summary lacks required columns: {missing}')
    audit = events.copy()
    audit['event_date'] = pd.to_datetime(audit['event_date'], errors='raise').dt.normalize()
    if audit['event_date'].duplicated().any():
        raise ValueError('event summary must contain one row per event date.')
    audit['selection_status'] = audit['event_date'].dt.day.eq(1).map({True: 'excluded_day01', False: 'eligible'})
    audit['selection_reason'] = audit['selection_status'].map({'excluded_day01': 'recorded_day_is_01_and_temporal_precision_is_not_verifiable', 'eligible': 'complete_r7d_and_recorded_day_not_01'})
    audit = audit.sort_values('event_date', kind='mergesort').reset_index(drop=True)
    pool = audit.loc[audit['selection_status'].eq('eligible')].copy()
    return (pool.reset_index(drop=True), audit)

def choose_representative_events(event_pool: pd.DataFrame, n_cases: int=3, min_gap_days: int=30) -> pd.DataFrame:
    if n_cases < 1 or min_gap_days < 1:
        raise ValueError('n_cases and min_gap_days must be positive.')
    required = {'event_date', 'positive_grid_count'}
    missing = sorted(required - set(event_pool.columns))
    if missing:
        raise KeyError(f'event pool lacks required columns: {missing}')
    candidates = event_pool.copy()
    candidates['event_date'] = pd.to_datetime(candidates['event_date'], errors='raise').dt.normalize()
    candidates['positive_grid_count'] = pd.to_numeric(candidates['positive_grid_count'], errors='raise')
    candidates = candidates.sort_values(['positive_grid_count', 'event_date'], ascending=[False, True], kind='mergesort')
    selected_rows = []
    selected_dates = []
    for row in candidates.itertuples(index=False):
        event_date = pd.Timestamp(row.event_date)
        if all((abs((event_date - prior).days) >= min_gap_days for prior in selected_dates)):
            selected_rows.append(row._asdict())
            selected_dates.append(event_date)
        if len(selected_rows) == n_cases:
            break
    if len(selected_rows) != n_cases:
        raise ValueError(f'only {len(selected_rows)} representative events satisfy min_gap_days={min_gap_days}.')
    selected = pd.DataFrame(selected_rows)
    selected['representative_rank'] = range(1, len(selected) + 1)
    selected['selection_rule'] = f'rank_by_positive_grid_count_desc_then_date_asc_min_gap_{min_gap_days}d'
    return selected.sort_values('representative_rank', kind='mergesort').reset_index(drop=True)

def paired_event_bootstrap_difference(daily_metrics: pd.DataFrame, method: str, reference_method: str, n_bootstrap: int=1000, seed: int=20260815) -> pd.DataFrame:
    required = {'method', 'event_date', 'area_fraction_target', 'positive_count', 'positive_captured', 'event_hit', 'lift_vs_random'}
    missing = sorted(required - set(daily_metrics.columns))
    if missing:
        raise KeyError(f'daily metrics lacks required columns: {missing}')
    if n_bootstrap < 1:
        raise ValueError('n_bootstrap must be positive.')
    work = daily_metrics.copy()
    work['event_date'] = pd.to_datetime(work['event_date'], errors='raise').dt.normalize()
    rows = []
    rng = np.random.default_rng(seed)
    for (fraction, group) in work.groupby('area_fraction_target', sort=True):
        left = group.loc[group['method'].eq(method)].copy()
        right = group.loc[group['method'].eq(reference_method)].copy()
        keys = ['event_date', 'area_fraction_target']
        if left.duplicated(keys).any() or right.duplicated(keys).any():
            raise ValueError('each method must have one record per event and area fraction.')
        paired = left.merge(right, on=keys, suffixes=('_method', '_reference'), validate='one_to_one')
        if paired.empty or len(paired) != len(left) or len(paired) != len(right):
            raise ValueError('methods do not share an identical event cohort.')

        def metrics_for(sample: pd.DataFrame) -> dict[str, float]:
            capture_method = sample['positive_captured_method'].sum() / sample['positive_count_method'].sum()
            capture_reference = sample['positive_captured_reference'].sum() / sample['positive_count_reference'].sum()
            return {'micro_positive_recall_difference': float(capture_method - capture_reference), 'event_hit_rate_difference': float(sample['event_hit_method'].mean() - sample['event_hit_reference'].mean()), 'mean_lift_difference': float(sample['lift_vs_random_method'].mean() - sample['lift_vs_random_reference'].mean())}
        estimate = metrics_for(paired)
        draws = {key: [] for key in estimate}
        for _ in range(n_bootstrap):
            index = rng.integers(0, len(paired), size=len(paired))
            result = metrics_for(paired.iloc[index])
            for (key, value) in result.items():
                draws[key].append(value)
        for (metric, value) in estimate.items():
            distribution = np.asarray(draws[metric], dtype=float)
            rows.append({'method': method, 'reference_method': reference_method, 'area_fraction_target': float(fraction), 'metric': metric, 'estimate': value, 'ci_lower': float(np.quantile(distribution, 0.025)), 'ci_upper': float(np.quantile(distribution, 0.975)), 'p_two_sided': float(min(1.0, 2.0 * min((distribution <= 0).mean(), (distribution >= 0).mean()))), 'event_date_count': int(len(paired)), 'bootstrap_iterations': int(n_bootstrap), 'bootstrap_unit': 'event_date_paired', 'seed': int(seed)})
    return pd.DataFrame(rows)

def five_model_mean_daily_metrics(daily_metrics: pd.DataFrame) -> pd.DataFrame:
    required = {'method', 'model', 'event_date', 'area_fraction_target', 'positive_count', 'positive_captured', 'event_hit', 'lift_vs_random'}
    missing = sorted(required - set(daily_metrics.columns))
    if missing:
        raise KeyError(f'daily metrics lacks required columns: {missing}')
    work = daily_metrics.copy()
    work['event_date'] = pd.to_datetime(work['event_date'], errors='raise').dt.normalize()
    keys = ['method', 'event_date', 'area_fraction_target']
    if work.duplicated(keys + ['model']).any():
        raise ValueError('each model must have one record per method, event and area fraction.')
    observation_counts = work.groupby(keys, dropna=False)['positive_count'].nunique(dropna=False)
    if not observation_counts.eq(1).all():
        raise ValueError('positive_count must be identical across five models for each observation.')
    aggregations = {'positive_count': ('positive_count', 'first'), 'positive_captured': ('positive_captured', 'mean'), 'event_hit': ('event_hit', 'mean'), 'lift_vs_random': ('lift_vs_random', 'mean'), 'model_count': ('model', 'nunique')}
    for column in ('selected_grid_count', 'selected_area_m2', 'selected_area_fraction'):
        if column in work.columns:
            aggregations[column] = (column, 'mean')
    averaged = work.groupby(keys, as_index=False, dropna=False).agg(**aggregations)
    averaged['positive_recall'] = averaged['positive_captured'] / averaged['positive_count']
    averaged['model'] = 'five_model_mean'
    return averaged
import hashlib
import re
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, precision_score, recall_score, roc_auc_score
GRID_PATTERN = re.compile('(\\d{4})_(\\d{4})$')
DATE_PATTERN = re.compile('(?<!\\d)((?:19|20)\\d{6})(?!\\d)')

def normalize_grid_id(value: object) -> str:
    text = str(value).strip()
    match = GRID_PATTERN.search(text)
    if not match:
        raise ValueError(f'无法识别网格ID：{value!r}')
    return f'grid_{match.group(1)}_{match.group(2)}'

def grid_row_col(value: object) -> Tuple[int, int]:
    grid_id = normalize_grid_id(value)
    match = GRID_PATTERN.search(grid_id)
    if match is None:
        raise ValueError(f'无法解析网格行列：{value!r}')
    column = int(match.group(1))
    row = int(match.group(2))
    return (row, column)

def sha256_file(path: Path | str, chunk_size: int=1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()

def build_rain_index(rain_dir: Path | str) -> Dict[pd.Timestamp, Path]:
    root = Path(rain_dir)
    if not root.is_dir():
        raise FileNotFoundError(f'降雨目录不存在：{root}')
    index: Dict[pd.Timestamp, Path] = {}
    for path in sorted(root.glob('*.tif')):
        match = DATE_PATTERN.search(path.name)
        if match is None:
            continue
        date = pd.to_datetime(match.group(1), format='%Y%m%d', errors='raise').normalize()
        if date in index:
            raise ValueError(f'同一日期存在多个降雨TIF：{date.date()} | {index[date]} | {path}')
        index[date] = path
    if not index:
        raise ValueError(f'未在目录中识别到逐日降雨TIF：{root}')
    return index

def validate_rain_coverage(event_dates: Iterable[object], rain_index: Dict[pd.Timestamp, Path], lookback_days: int=6) -> None:
    missing = []
    for value in event_dates:
        event_date = pd.Timestamp(value).normalize()
        for offset in range(int(lookback_days) + 1):
            required_date = event_date - pd.Timedelta(days=offset)
            if required_date not in rain_index:
                missing.append({'event_date': event_date.strftime('%Y-%m-%d'), 'required_date': required_date.strftime('%Y-%m-%d'), 'offset': offset})
    if missing:
        raise ValueError(f'事件日期的降雨窗口不完整：missing={len(missing)}, examples={missing[:10]}')

def filter_complete_rain_windows(positives: pd.DataFrame, rain_index: Dict[pd.Timestamp, Path], lookback_days: int=6) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if 'event_date' not in positives.columns:
        raise KeyError('正样本表缺少event_date。')
    work = positives.copy()
    work['event_date'] = pd.to_datetime(work['event_date'], errors='raise').dt.normalize()
    complete_dates = set()
    incomplete_dates = set()
    for event_date in sorted(work['event_date'].unique()):
        date = pd.Timestamp(event_date).normalize()
        required = [date - pd.Timedelta(days=offset) for offset in range(int(lookback_days) + 1)]
        if all((value in rain_index for value in required)):
            complete_dates.add(date)
        else:
            incomplete_dates.add(date)
    kept = work.loc[work['event_date'].isin(complete_dates)].copy()
    excluded = work.loc[work['event_date'].isin(incomplete_dates)].copy()
    return (kept.sort_values(['event_date', 'unique_id'], kind='mergesort').reset_index(drop=True), excluded.sort_values(['event_date', 'unique_id'], kind='mergesort').reset_index(drop=True))

def sample_raster_points(raster_path: Path | str, longitude: Sequence[float], latitude: Sequence[float]) -> np.ndarray:
    import rasterio
    lon = np.asarray(longitude, dtype=float)
    lat = np.asarray(latitude, dtype=float)
    if lon.shape != lat.shape:
        raise ValueError('经度和纬度数组形状不一致。')
    if not np.isfinite(lon).all() or not np.isfinite(lat).all():
        raise ValueError('采样坐标存在非有限值。')
    with rasterio.open(raster_path) as source:
        (x, y) = (lon, lat)
        if source.crs is not None:
            source_crs = CRS.from_user_input(source.crs)
            if source_crs != CRS.from_epsg(4326):
                transformer = Transformer.from_crs(CRS.from_epsg(4326), source_crs, always_xy=True)
                (x, y) = transformer.transform(lon, lat)
        sampled = list(source.sample(zip(x, y), indexes=1, masked=True))
        values = np.asarray([np.nan if np.ma.is_masked(item[0]) else float(item[0]) for item in sampled], dtype=np.float32)
        nodata = source.nodata
        if nodata is not None and np.isfinite(nodata):
            values[np.isclose(values, float(nodata), equal_nan=False)] = np.nan
    values[values < 0] = 0.0
    return values

def strict_rain_coverage_mask(rain_tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(rain_tensor, dtype=float)
    if values.ndim != 3 or values.shape[2] != 7:
        raise ValueError('rain_tensor must have shape (event_date, grid, 7).')
    missing = ~np.isfinite(values)
    return (~missing.any(axis=(0, 2)), missing.sum(axis=(0, 2), dtype=np.int64))

def external_prediction_grid_count(audit: dict) -> int:
    value = audit.get('external_prediction_grid_count', audit.get('grid_count'))
    try:
        count = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError('build audit has no valid external prediction grid count.') from exc
    if count <= 0:
        raise ValueError('external prediction grid count must be positive.')
    return count

def _prepare_grids(grids: pd.DataFrame) -> pd.DataFrame:
    required = {'unique_id', '县'}
    missing = sorted(required - set(grids.columns))
    if missing:
        raise KeyError(f'网格表缺少字段：{missing}')
    work = grids.copy()
    work['unique_id'] = work['unique_id'].map(normalize_grid_id)
    if '行' not in work.columns or '列' not in work.columns:
        parsed = work['unique_id'].map(grid_row_col)
        work['行'] = [item[0] for item in parsed]
        work['列'] = [item[1] for item in parsed]
    work['行'] = pd.to_numeric(work['行'], errors='raise').astype(int)
    work['列'] = pd.to_numeric(work['列'], errors='raise').astype(int)
    if work['unique_id'].duplicated().any():
        duplicate = work.loc[work['unique_id'].duplicated(), 'unique_id'].head().tolist()
        raise ValueError(f'网格表存在重复unique_id：{duplicate}')
    return work.reset_index(drop=True)

def deduplicate_positive_grid_dates(landslides: pd.DataFrame, grids: pd.DataFrame, city: str) -> pd.DataFrame:
    required = {'unique_id', '滑坡发生时间', '市'}
    missing = sorted(required - set(landslides.columns))
    if missing:
        raise KeyError(f'滑坡表缺少字段：{missing}')
    grid_work = _prepare_grids(grids)
    work = landslides.loc[landslides['市'].astype(str).eq(str(city))].copy()
    if work.empty:
        raise ValueError(f'滑坡表中没有目标区域记录：{city}')
    work['unique_id'] = work['unique_id'].map(normalize_grid_id)
    work['event_date'] = pd.to_datetime(work['滑坡发生时间'], errors='raise').dt.normalize()
    grouped = work.groupby(['unique_id', 'event_date'], as_index=False, sort=True).size().rename(columns={'size': 'event_slide_count'})
    grouped = grouped.merge(grid_work, on='unique_id', how='left', validate='many_to_one', indicator=True)
    missing_grid = grouped.loc[grouped['_merge'].ne('both'), 'unique_id'].tolist()
    if missing_grid:
        raise ValueError(f'目标区域滑坡网格不在静态底表：{missing_grid[:10]}')
    grouped = grouped.drop(columns='_merge')
    grouped['event_slide_count'] = grouped['event_slide_count'].astype(int)
    return grouped.sort_values(['event_date', 'unique_id'], kind='mergesort').reset_index(drop=True)

def attach_rain_features(frame: pd.DataFrame, rain_tensor: np.ndarray, grid_ids: Sequence[object], event_dates: Sequence[object]) -> pd.DataFrame:
    tensor = np.asarray(rain_tensor)
    if tensor.ndim != 3 or tensor.shape[2] != 7:
        raise ValueError(f'降雨张量必须为(date, grid, 7)：actual={tensor.shape}')
    canonical_ids = [normalize_grid_id(value) for value in grid_ids]
    normalized_dates = [pd.Timestamp(value).normalize() for value in event_dates]
    if tensor.shape[:2] != (len(normalized_dates), len(canonical_ids)):
        raise ValueError(f'降雨张量前两维与日期/网格索引不一致：tensor={tensor.shape}, dates={len(normalized_dates)}, grids={len(canonical_ids)}')
    grid_index = {value: index for (index, value) in enumerate(canonical_ids)}
    date_index = {value: index for (index, value) in enumerate(normalized_dates)}
    if len(grid_index) != len(canonical_ids) or len(date_index) != len(normalized_dates):
        raise ValueError('网格索引或日期索引存在重复。')
    output = frame.copy()
    output['unique_id'] = output['unique_id'].map(normalize_grid_id)
    output['event_date'] = pd.to_datetime(output['event_date'], errors='raise').dt.normalize()
    missing_ids = sorted(set(output['unique_id']) - set(grid_index))
    missing_dates = sorted(set(output['event_date']) - set(date_index))
    if missing_ids or missing_dates:
        raise ValueError(f'待附加样本不在降雨张量索引：missing_ids={missing_ids[:5]}, missing_dates={[str(x.date()) for x in missing_dates[:5]]}')
    date_positions = output['event_date'].map(date_index).to_numpy(dtype=int)
    grid_positions = output['unique_id'].map(grid_index).to_numpy(dtype=int)
    selected = tensor[date_positions, grid_positions, :]
    rain_columns = ['当日降雨'] + [f'前{offset}日降雨' for offset in range(1, 7)]
    for (offset, column) in enumerate(rain_columns):
        output[column] = selected[:, offset].astype(np.float32)
    return output

def prepare_raw_features(frame: pd.DataFrame, processed_data: dict) -> pd.DataFrame:
    if 'feature_cols' not in processed_data:
        raise KeyError('冻结预处理包缺少feature_cols。')
    feature_cols = list(processed_data['feature_cols'])
    missing = sorted(set(feature_cols) - set(frame.columns))
    if missing:
        raise KeyError(f'外部评价表缺少训练原始特征：{missing}')
    output = frame[feature_cols].copy()
    num_cols = list(processed_data.get('num_cols', []))
    cat_cols = list(processed_data.get('cat_cols', []))
    numeric_fill = processed_data.get('numeric_fill_values', {}) or {}
    categorical_fill = processed_data.get('categorical_fill_values', {}) or {}
    iqr_bounds = processed_data.get('iqr_bounds', {}) or {}
    train_df = processed_data.get('train_df')
    for column in num_cols:
        output[column] = pd.to_numeric(output[column], errors='coerce')
        fill_value = numeric_fill.get(column)
        if fill_value is None and isinstance(train_df, pd.DataFrame) and (column in train_df):
            fill_value = pd.to_numeric(train_df[column], errors='coerce').median()
        if fill_value is None or not np.isfinite(float(fill_value)):
            raise ValueError(f'冻结预处理包无法提供数值填充值：{column}')
        output[column] = output[column].fillna(float(fill_value))
        bounds = iqr_bounds.get(column, {}) or {}
        lower = bounds.get('lower')
        upper = bounds.get('upper')
        if lower is not None and upper is not None:
            output[column] = output[column].clip(float(lower), float(upper))
    for column in cat_cols:
        fill_value = categorical_fill.get(column)
        if fill_value is None and isinstance(train_df, pd.DataFrame) and (column in train_df):
            mode = train_df[column].mode(dropna=True)
            fill_value = mode.iloc[0] if len(mode) else None
        if fill_value is None:
            raise ValueError(f'冻结预处理包无法提供类别填充值：{column}')
        output[column] = output[column].fillna(fill_value).astype(str).replace({'': str(fill_value), 'nan': str(fill_value), 'NaN': str(fill_value), 'None': str(fill_value), '<NA>': str(fill_value)})
    return output


def binary_metrics(y_true: Sequence[int], probability: Sequence[float], threshold: float=0.5) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    if y.shape != p.shape:
        raise ValueError('标签与概率形状不一致。')
    if not np.isin(y, [0, 1]).all():
        raise ValueError('标签必须为0/1。')
    if not np.isfinite(p).all():
        raise ValueError('概率存在非有限值。')
    prediction = (p >= float(threshold)).astype(int)
    (tn, fp, fn, tp) = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    precision = precision_score(y, prediction, zero_division=0)
    recall = recall_score(y, prediction, zero_division=0)
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    denominator = tp + fp + fn
    csi = float(tp / denominator) if denominator else 0.0
    far = float(fp / (tp + fp)) if tp + fp else 0.0
    return {'ROC_AUC': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan, 'PR_AUC': float(pr_auc(y, p)), 'Accuracy': float(accuracy_score(y, prediction)), 'Precision': float(precision), 'Recall': float(recall), 'F1': float(f1), 'MSE': float(mean_squared_error(y, p)), 'POD': float(recall), 'FAR': float(far), 'CSI': float(csi), 'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn), 'threshold': float(threshold)}

def area_rank_metrics(y_true: Sequence[int], probability: Sequence[float], area_m2: Sequence[float], fractions: Iterable[float]=(0.01, 0.03, 0.05, 0.10, 0.20)) -> Tuple[pd.DataFrame, pd.DataFrame]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    area = np.asarray(area_m2, dtype=float)
    if not y.shape == p.shape == area.shape:
        raise ValueError('标签、概率和面积形状不一致。')
    if not np.isin(y, [0, 1]).all():
        raise ValueError('标签必须为0/1。')
    if not np.isfinite(p).all():
        raise ValueError('概率存在非有限值。')
    if not np.isfinite(area).all() or (area <= 0).any():
        raise ValueError('网格面积必须为有限正数。')
    if y.sum() == 0:
        raise ValueError('当前日期没有正样本，无法计算命中指标。')
    order = np.argsort(-p, kind='mergesort')
    y_ordered = y[order]
    p_ordered = p[order]
    area_ordered = area[order]
    cumulative_area = np.cumsum(area_ordered)
    total_area = float(cumulative_area[-1])
    positive_total = int(y.sum())
    rows = []
    for fraction in fractions:
        fraction = float(fraction)
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f'非法面积比例：{fraction}')
        target_area = total_area * fraction
        selected_count = int(np.searchsorted(cumulative_area, target_area, side='right'))
        selected_count = max(1, min(selected_count, len(order)))
        selected_area = float(cumulative_area[selected_count - 1])
        selected_fraction = selected_area / total_area
        captured = int(y_ordered[:selected_count].sum())
        recall = captured / positive_total
        rows.append({'area_fraction_target': fraction, 'selected_grid_count': selected_count, 'selected_area_m2': selected_area, 'selected_area_fraction': selected_fraction, 'positive_count': positive_total, 'positive_captured': captured, 'positive_recall': recall, 'event_hit': int(captured > 0), 'lift_vs_random': recall / selected_fraction})
    positive_positions = np.flatnonzero(y_ordered == 1)
    denominator = max(1, len(order) - 1)
    positive_rows = pd.DataFrame({'original_index': order[positive_positions], 'rank': positive_positions + 1, 'risk_probability': p_ordered[positive_positions], 'risk_percentile': 1.0 - positive_positions / denominator, 'cumulative_area_fraction': cumulative_area[positive_positions] / total_area})
    return (pd.DataFrame(rows), positive_rows)


import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Dict, Sequence
import joblib
import numpy as np
import pandas as pd
PATCH_ID = 'NANPING_EXTERNAL_VALIDATION_V1'
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get('LANDSLIDE_PROJECT_ROOT', str(Path(__file__).resolve().parent / 'project')))
DATA_DIR = Path(os.environ.get('LANDSLIDE_NANPING_DATA', str(Path(__file__).resolve().parent / 'inputs/nanping')))
OUTPUT_DIR = Path(os.environ.get('LANDSLIDE_NANPING_OUTPUT', str(Path(__file__).resolve().parent / 'outputs/nanping')))
PYTHON_SEED = 20260815
AREA_FRACTIONS = (0.01, 0.03, 0.05, 0.10, 0.20)
RAIN_COLUMNS = ['当日降雨'] + [f'前{offset}日降雨' for offset in range(1, 7)]
MODEL_ORDER = ('LR', 'RF', 'XGBoost', 'GradientBoosting', 'LightGBM')
METHOD_SPECS = {}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='南平冻结模型外部验证')
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--bootstrap-iterations', type=int, default=1000)
    parser.add_argument('--check-only', action='store_true')
    return parser.parse_args()

def load_bundle(path: Path) -> dict:
    with path.open('rb') as handle:
        bundle = pickle.load(handle)
    required = {'feature_cols', 'preprocessor', 'processed_feature_names', 'X_train'}
    missing = sorted(required - set(bundle))
    if missing:
        raise KeyError(f'冻结预处理包缺少字段：{path} -> {missing}')
    if len(bundle['feature_cols']) != 22:
        raise ValueError(f'冻结原始特征不是22维：{path}')
    if bundle['preprocessor'] is None or not hasattr(bundle['preprocessor'], 'transform'):
        raise TypeError(f'冻结预处理器不可用：{path}')
    return bundle

def load_method_objects() -> Dict[str, dict]:
    objects = {}
    for (key, spec) in METHOD_SPECS.items():
        for field in ('bundle', 'model_root'):
            if not spec[field].is_file():
                if field == 'model_root' and spec[field].is_dir():
                    continue
                raise FileNotFoundError(f'{key}冻结对象不存在：{field}={spec[field]}')
        bundle = load_bundle(spec['bundle'])
        expected_dim = len(bundle['processed_feature_names'])
        model_paths = {name: spec['model_root'] / name / f'{name}.joblib' for name in MODEL_ORDER}
        missing_models = [str(path) for path in model_paths.values() if not path.is_file()]
        if missing_models:
            raise FileNotFoundError(f'{key}五个冻结模型不完整：{missing_models}')
        model_objects = {name: joblib.load(path) for (name, path) in model_paths.items()}
        for (name, model) in model_objects.items():
            actual_dim = int(getattr(model, 'n_features_in_', expected_dim))
            if actual_dim != expected_dim:
                raise ValueError(f'{key}/{name}模型与预处理维度不一致：model={actual_dim}, bundle={expected_dim}')
        objects[key] = {**spec, 'bundle_object': bundle, 'model_paths': model_paths, 'model_objects': model_objects, 'processed_dim': expected_dim}
    return objects

def transform_features(frame: pd.DataFrame, bundle: dict, expected_dim: int) -> np.ndarray:
    raw = prepare_raw_features(frame, bundle)
    transformed = bundle['preprocessor'].transform(raw)
    if hasattr(transformed, 'toarray'):
        transformed = transformed.toarray()
    matrix = np.asarray(transformed, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != expected_dim or (not np.isfinite(matrix).all()):
        raise ValueError(f'冻结预处理输出异常：{matrix.shape}, expected_dim={expected_dim}')
    return matrix

def predict_probability(model: object, matrix: np.ndarray) -> np.ndarray:
    if model.__class__.__name__ == 'LogisticRegression' and hasattr(model, 'coef_') and hasattr(model, 'intercept_'):
        coefficient = np.asarray(model.coef_, dtype=np.float64).reshape(-1)
        score = (np.asarray(matrix, dtype=np.float64) * coefficient).sum(axis=1)
        score += float(np.asarray(model.intercept_, dtype=np.float64).reshape(-1)[0])
        probability = 1.0 / (1.0 + np.exp(-np.clip(score, -50.0, 50.0)))
    elif hasattr(model, 'predict_proba'):
        result = np.asarray(model.predict_proba(matrix))
        probability = result[:, 1] if result.ndim == 2 and result.shape[1] >= 2 else result.reshape(-1)
    elif hasattr(model, 'decision_function'):
        score = np.asarray(model.decision_function(matrix), dtype=float).reshape(-1)
        probability = 1.0 / (1.0 + np.exp(-np.clip(score, -50.0, 50.0)))
    else:
        probability = np.asarray(model.predict(matrix), dtype=float).reshape(-1)
    probability = np.asarray(probability, dtype=float)
    if len(probability) != len(matrix) or not np.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any():
        raise ValueError('冻结模型输出不是有限的[0,1]概率。')
    return probability

def external_data_paths(data_dir: Path) -> dict[str, Path]:
    return {'static': data_dir / '南平网格静态特征与面积.csv', 'positive': data_dir / '南平正样本网格日期.csv', 'events': data_dir / '南平事件日期.csv', 'rain': data_dir / '南平事件日全域7日降雨.npz', 'audit': data_dir / 'build_audit.json'}

def external_data_is_complete(data_dir: Path) -> bool:
    return all((path.is_file() for path in external_data_paths(data_dir).values()))

def load_external_population(data_dir: Path) -> dict:
    files = external_data_paths(data_dir)
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'南平外部数据不完整：{missing}')
    static = pd.read_csv(files['static'], encoding='utf-8-sig')
    positive = pd.read_csv(files['positive'], encoding='utf-8-sig', parse_dates=['event_date'])
    events = pd.read_csv(files['events'], encoding='utf-8-sig', parse_dates=['event_date'])
    static['unique_id'] = static['unique_id'].map(normalize_grid_id)
    positive['unique_id'] = positive['unique_id'].map(normalize_grid_id)
    with np.load(files['rain'], allow_pickle=False) as package:
        rainfall = package['rainfall'].astype(np.float32, copy=False)
        grid_ids = package['grid_ids'].astype(str).tolist()
        event_dates = package['event_dates'].astype(str).tolist()
        rain_columns = package['rain_columns'].astype(str).tolist()
    if static['unique_id'].duplicated().any() or grid_ids != static['unique_id'].tolist():
        raise ValueError('南平静态网格与降雨张量网格身份或顺序不一致。')
    if rain_columns != RAIN_COLUMNS or rainfall.shape != (len(event_dates), len(grid_ids), 7):
        raise ValueError('南平R7d张量结构异常。')
    if not np.isfinite(rainfall).all():
        raise ValueError('南平R7d张量存在非有限值。')
    if sorted(events['event_date'].dt.strftime('%Y-%m-%d')) != event_dates:
        raise ValueError('南平事件表与降雨张量事件日期不一致。')
    return {'files': files, 'static': static, 'positive': positive, 'events': events, 'rainfall': rainfall, 'grid_ids': grid_ids, 'event_dates': event_dates}

def build_labels(positive: pd.DataFrame, grid_ids: Sequence[str], event_dates: Sequence[str]) -> np.ndarray:
    grid_index = {key: index for (index, key) in enumerate(grid_ids)}
    date_index = {pd.Timestamp(value).normalize(): index for (index, value) in enumerate(event_dates)}
    labels = np.zeros((len(event_dates), len(grid_ids)), dtype=np.uint8)
    for row in positive.itertuples(index=False):
        labels[date_index[pd.Timestamp(row.event_date).normalize()], grid_index[row.unique_id]] = 1
    return labels

def event_index(event_dates: Sequence[str], selected: pd.DataFrame) -> list[int]:
    lookup = {pd.Timestamp(value).normalize(): index for (index, value) in enumerate(event_dates)}
    return [lookup[pd.Timestamp(value).normalize()] for value in selected['event_date']]

def run_event_validation(population: dict, methods: Dict[str, dict], selected_events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    static = population['static']
    grid_ids = population['grid_ids']
    dates = population['event_dates']
    label_tensor = build_labels(population['positive'], grid_ids, dates)
    selected_indices = event_index(dates, selected_events)
    selected_dates = [dates[index] for index in selected_indices]
    probabilities = np.empty((len(methods), len(MODEL_ORDER), len(selected_indices), len(grid_ids)), dtype=np.float32)
    (daily_rows, rank_rows) = ([], [])
    start = time.time()
    for (output_date_index, source_date_index) in enumerate(selected_indices):
        frame = static.copy()
        for (offset, column) in enumerate(RAIN_COLUMNS):
            frame[column] = population['rainfall'][source_date_index, :, offset]
        y_true = label_tensor[source_date_index]
        for (method_index, (method, objects)) in enumerate(methods.items()):
            matrix = transform_features(frame, objects['bundle_object'], objects['processed_dim'])
            for (model_index, model_name) in enumerate(MODEL_ORDER):
                probability = predict_probability(objects['model_objects'][model_name], matrix)
                probabilities[method_index, model_index, output_date_index] = probability.astype(np.float32)
                (daily, ranks) = area_rank_metrics(y_true, probability, static['grid_area_m2'].to_numpy(dtype=float), AREA_FRACTIONS)
                daily.insert(0, 'event_date', selected_dates[output_date_index])
                daily.insert(0, 'model', model_name)
                daily.insert(0, 'method_name', objects['method_name'])
                daily.insert(0, 'method', method)
                daily_rows.append(daily)
                ranks['unique_id'] = [grid_ids[int(index)] for index in ranks['original_index'].to_numpy(dtype=int)]
                ranks['event_date'] = selected_dates[output_date_index]
                ranks['model'] = model_name
                ranks['method'] = method
                ranks['method_name'] = objects['method_name']
                rank_rows.append(ranks)
        if (output_date_index + 1) % 10 == 0 or output_date_index + 1 == len(selected_indices):
            print(f'   南平可信事件全域预测：{output_date_index + 1}/{len(selected_indices)} | elapsed={time.time() - start:.1f}s')
    daily_metrics = pd.concat(daily_rows, ignore_index=True)
    positive_ranks = pd.concat(rank_rows, ignore_index=True)
    summary_rows = []
    y_flat = label_tensor[selected_indices].reshape(-1)
    for (method_index, (method, objects)) in enumerate(methods.items()):
        for (model_index, model_name) in enumerate(MODEL_ORDER):
            full = binary_metrics(y_flat, probabilities[method_index, model_index].reshape(-1), threshold=0.5)
            method_daily = daily_metrics.loc[daily_metrics['method'].eq(method) & daily_metrics['model'].eq(model_name)]
            for (fraction, group) in method_daily.groupby('area_fraction_target', sort=True):
                summary_rows.append({'method': method, 'method_name': objects['method_name'], 'model': model_name, 'model_count': 1, 'event_date_count': int(len(selected_indices)), 'grid_count_per_date': int(len(grid_ids)), 'positive_grid_date_count': int(y_flat.sum()), 'area_fraction_target': float(fraction), 'positive_recall': float(group['positive_captured'].sum() / group['positive_count'].sum()), 'event_hit_rate': float(group['event_hit'].mean()), 'mean_lift_vs_random': float(group['lift_vs_random'].mean()), 'full_ROC_AUC': full['ROC_AUC'], 'full_PR_AUC': full['PR_AUC'], 'full_MSE': full['MSE']})
    summary = pd.DataFrame(summary_rows)
    mean_summary = summary.groupby(['method', 'method_name', 'event_date_count', 'grid_count_per_date', 'positive_grid_date_count', 'area_fraction_target'], as_index=False, dropna=False).agg(model_count=('model', 'nunique'), positive_recall=('positive_recall', 'mean'), event_hit_rate=('event_hit_rate', 'mean'), mean_lift_vs_random=('mean_lift_vs_random', 'mean'), full_ROC_AUC=('full_ROC_AUC', 'mean'), full_PR_AUC=('full_PR_AUC', 'mean'), full_MSE=('full_MSE', 'mean'))
    mean_summary['model'] = 'five_model_mean'
    summary = pd.concat([summary, mean_summary[summary.columns]], ignore_index=True)
    return (daily_metrics, summary, positive_ranks, probabilities)

def run(args: argparse.Namespace) -> None:
    print('[RUN] 南平外部验证')
    if args.bootstrap_iterations < 1:
        raise ValueError('--bootstrap-iterations must be positive.')
    data_dir = args.data_dir.resolve()
    methods = load_method_objects()
    if args.check_only and (not external_data_is_complete(data_dir)):
        print(json.dumps({'models': list(MODEL_ORDER), 'method_processed_dims': {key: int(value['processed_dim']) for (key, value) in methods.items()}, 'external_data_ready': False}, ensure_ascii=False, indent=2))
        print('[CHECK-ONLY] 四组冻结预处理器和五模型均检查通过；南平外部数据尚未构建，跳过事件池检查。')
        return
    population = load_external_population(data_dir)
    (pool, selection_audit) = select_precise_event_pool(population['events'])
    selected_positive = population['positive'].loc[population['positive']['event_date'].isin(pool['event_date'])].copy()
    if pool.empty or selected_positive.empty:
        raise ValueError('可信南平事件池为空。')
    selected_events = choose_representative_events(pool, n_cases=3, min_gap_days=30)
    if args.check_only:
        print(json.dumps({'eligible_event_dates': int(len(pool)), 'eligible_positive_grid_dates': int(len(selected_positive)), 'representative_events': selected_events['event_date'].dt.strftime('%Y-%m-%d').tolist(), 'models': list(MODEL_ORDER), 'method_processed_dims': {key: int(value['processed_dim']) for (key, value) in methods.items()}}, ensure_ascii=False, indent=2))
        print('[CHECK-ONLY] 事件池、代表事件、四组冻结预处理器和五模型均检查通过；未执行预测。')
        return
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (daily, summary, ranks, probabilities) = run_event_validation(population, methods, pool)
    mean_daily = five_model_mean_daily_metrics(daily)
    mean_daily['method_name'] = mean_daily['method'].map({key: value['method_name'] for (key, value) in methods.items()})
    daily_with_mean = pd.concat([daily, mean_daily[daily.columns]], ignore_index=True)
    daily_with_mean['event_date'] = pd.to_datetime(daily_with_mean['event_date'], errors='raise', format='mixed').dt.strftime('%Y-%m-%d')
    bootstrap_inputs = [(model_name, daily.loc[daily['model'].eq(model_name)].copy()) for model_name in MODEL_ORDER]
    bootstrap_inputs.append(('five_model_mean', mean_daily))
    pairwise_parts = []
    for (model_name, model_daily) in bootstrap_inputs:
        for reference in (key for key in methods if key != 'G3'):
            pair = paired_event_bootstrap_difference(model_daily, 'G3', reference, args.bootstrap_iterations, PYTHON_SEED)
            pair.insert(2, 'model', model_name)
            pairwise_parts.append(pair)
    pairwise = pd.concat(pairwise_parts, ignore_index=True)
    pool.to_csv(output_dir / '01_南平可信外部事件池.csv', index=False, encoding='utf-8-sig', date_format='%Y-%m-%d')
    selection_audit.to_csv(output_dir / '00_南平事件筛选审计.csv', index=False, encoding='utf-8-sig', date_format='%Y-%m-%d')
    selected_events.to_csv(output_dir / '02_正文代表性事件.csv', index=False, encoding='utf-8-sig', date_format='%Y-%m-%d')
    daily_with_mean.to_csv(output_dir / '03_四组五模型逐事件固定面积指标.csv', index=False, encoding='utf-8-sig', date_format='%Y-%m-%d')
    summary.to_csv(output_dir / '04_四组五模型可信事件池全域汇总.csv', index=False, encoding='utf-8-sig')
    pairwise.to_csv(output_dir / '05_G3对照方法事件配对Bootstrap.csv', index=False, encoding='utf-8-sig')
    ranks.to_csv(output_dir / '06_正样本网格风险排序.csv', index=False, encoding='utf-8-sig', date_format='%Y-%m-%d')
    np.savez_compressed(output_dir / '07_四组五模型事件全域风险概率.npz', probabilities=probabilities, methods=np.asarray(list(methods), dtype='U64'), models=np.asarray(MODEL_ORDER, dtype='U20'), event_dates=np.asarray(pool['event_date'].dt.strftime('%Y-%m-%d'), dtype='U10'), grid_ids=np.asarray(population['grid_ids'], dtype='U32'))
    outputs = [path for path in output_dir.iterdir() if path.is_file()]
    audit = {'patch_id': PATCH_ID, 'protocol': 'single_city_nanping_event_based_full_grid_external_validation', 'target_city': '南平市', 'nanping_fit_called': False, 'nanping_model_selection_used': False, 'source_frozen_methods': {key: {'method_name': value['method_name'], 'bundle': str(value['bundle']), 'bundle_sha256': sha256_file(value['bundle']), 'models': {model_name: {'path': str(value['model_paths'][model_name]), 'sha256': sha256_file(value['model_paths'][model_name])} for model_name in MODEL_ORDER}, 'processed_dim': int(value['processed_dim'])} for (key, value) in methods.items()}, 'frozen_models': list(MODEL_ORDER), 'five_model_mean_definition': 'arithmetic_mean_of_five_independently_frozen_model_metrics_or_predictions_per_event_area; labels_are_not_duplicated', 'external_population_grid_count': int(len(population['grid_ids'])), 'candidate_event_date_count': int(len(population['events'])), 'eligible_event_date_count': int(len(pool)), 'eligible_positive_grid_date_count': int(len(selected_positive)), 'excluded_day01_event_date_count': int((selection_audit['selection_status'] == 'excluded_day01').sum()), 'representative_events': selected_events['event_date'].dt.strftime('%Y-%m-%d').tolist(), 'area_fractions': list(AREA_FRACTIONS), 'bootstrap_iterations': int(args.bootstrap_iterations), 'bootstrap_unit': 'event_date_paired', 'output_sha256': {path.name: sha256_file(path) for path in outputs}}
    with (output_dir / 'evaluation_audit.json').open('w', encoding='utf-8') as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)
    print(f'[DONE] 南平外部验证完成：{output_dir}')

def load_method_specs():
    config_path = Path(os.environ.get('LANDSLIDE_METHODS_JSON', str(Path(__file__).resolve().parent / 'methods.json'))).resolve()
    with config_path.open(encoding='utf-8') as handle:
        raw = json.load(handle)
    if set(raw) != {'G0', 'G3', 'LWP_ST_ADAPT', 'HCS_ADAPT'}:
        raise ValueError('methods.json must contain G0, G3, LWP_ST_ADAPT and HCS_ADAPT')
    return {key: {'method_name': value['method_name'], 'bundle': (config_path.parent / value['bundle']).resolve(), 'model_root': (config_path.parent / value['model_root']).resolve()} for (key, value) in raw.items()}
if __name__ == '__main__':
    args = parse_args()
    METHOD_SPECS = load_method_specs()
    run(args)
