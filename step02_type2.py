from __future__ import annotations
import os
from pathlib import Path

import type2_support as base
import spatial_support as kg_support
from type2_support import add_dominant_mechanisms, add_spatial_blocks, assign_background_risk_levels, fit_background_risk_thresholds
from type2_support import MECHANISM_GROUPS as SUPPORT_MECHANISM_GROUPS, CORE_GROUPS as SUPPORT_CORE_GROUPS, AMPLIFYING_GROUPS as SUPPORT_AMPLIFYING_GROUPS, apply_noncompensatory_gate, build_attribute_group_map_from_stats, clean_id, compute_mechanism_evidence, fit_mechanism_model
import argparse
from collections import Counter
from datetime import timedelta
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get('LANDSLIDE_PROJECT_ROOT', str(Path(__file__).resolve().parent / 'project')))
BASELINE_EXPERIMENT_DIR = PROJECT_ROOT / '01-基准实验正负样本-正样本加随机时间+缓冲区外随机采样'
BASELINE_RESULT_DIR = BASELINE_EXPERIMENT_DIR / '实验结果'
MECHANISM_GROUPS: Tuple[str, ...] = ('G1_TERRAIN', 'G2_MATERIAL', 'G3_HYDRO', 'G4_HUMAN', 'G5_COVER')
CORE_GROUPS: Tuple[str, ...] = ('G1_TERRAIN', 'G2_MATERIAL')
AMPLIFYING_GROUPS: Tuple[str, ...] = ('G3_HYDRO', 'G4_HUMAN', 'G5_COVER')
MECHANISM_GROUP_LABELS: Mapping[str, str] = {'G1_TERRAIN': '地形条件', 'G2_MATERIAL': '物质条件', 'G3_HYDRO': '水文条件', 'G4_HUMAN': '人类活动', 'G5_COVER': '覆盖条件'}
if tuple(SUPPORT_MECHANISM_GROUPS) != MECHANISM_GROUPS:
    raise RuntimeError(f'支持模块机制组不一致：{SUPPORT_MECHANISM_GROUPS}')
if tuple(SUPPORT_CORE_GROUPS) != CORE_GROUPS or tuple(SUPPORT_AMPLIFYING_GROUPS) != AMPLIFYING_GROUPS:
    raise RuntimeError('支持模块核心/放大机制组定义与C1冻结定义不一致。')
PATCH_VERSION = 'TYPE2_KG_DUAL_ARM_V1'
FINAL_VARIANT = 'C1_BASELINE_TYPE1_KG_MECHANISM_ANCHORED_DUAL_ARM'
FINAL_METHOD_NAME = '最终联合方法_G3_Type1_L45M45H10_Type2_C1Full'
TYPE2_NEGATIVE_TYPE = 'Type2_C1_KGMechanismAnchored_DualArm_TargetedRain'
UNIQUE_ID_COL = 'unique_id'
TIME_COL = '滑坡发生时间'
LABEL_COL = '有无滑坡'
NEG_TYPE_COL = '负样本类别'
LON_COL = '经度'
LAT_COL = '纬度'
RAIN_COLS = ['当日降雨'] + [f'前{i}日降雨' for i in range(1, 7)]
STRUCTURED_PUBLIC_FILES = ('结构化公共验证集_固定_带降雨.csv', '结构化公共测试集_固定_带降雨.csv')
C1_ARM_A = 'A_LOWBG_STRONGER_RAIN'
C1_STRATUM_B_M = 'B_MIDBG_LOW_RAIN'
C1_STRATUM_B_H = 'B_HIGHBG_LOW_RAIN'
C1_ACTIVE_STRATA = (C1_ARM_A, C1_STRATUM_B_M, C1_STRATUM_B_H)
C1_B_STRATA = (C1_STRATUM_B_M, C1_STRATUM_B_H)
base.VARIANT_SPECS[FINAL_VARIANT] = {'spatial_rule': 'kg_mechanism_role_eligibility_then_seeded_random_grid_then_targeted_rain', 'deduplicate': False, 'negative_type': TYPE2_NEGATIVE_TYPE}

class Defaults:
    PROJECT_ROOT = PROJECT_ROOT
    BASELINE_EXPERIMENT_DIR = BASELINE_EXPERIMENT_DIR
    BASELINE_RESULT_DIR = BASELINE_RESULT_DIR
    TYPE1_RESULT_CANDIDATES = (BASELINE_RESULT_DIR, BASELINE_EXPERIMENT_DIR)
    PUBLIC_EVAL_DIR = BASELINE_RESULT_DIR
    MASTER_POSITIVE = Path(os.environ.get('LANDSLIDE_INVENTORY', str(Path(__file__).resolve().parent / 'inputs/inventory.csv')))
    GRID_SHP = Path(os.environ.get('LANDSLIDE_GRID', str(Path(__file__).resolve().parent / 'inputs/grid.shp')))
    STATIC_XLSX = Path(os.environ.get('LANDSLIDE_STATIC', str(Path(__file__).resolve().parent / 'inputs/static.xlsx')))
    RAIN_TIF_DIR = Path(os.environ.get('LANDSLIDE_RAIN_DIR', str(Path(__file__).resolve().parent / 'inputs/rain')))
    KG_DIR = PROJECT_ROOT / '00-基础图谱构建' / 'grid_centric_kg'
    KG_EDGE = KG_DIR / 'grid_centric_landslide_kg_entity_only_edges.csv'
    KG_ATTR_STATS = KG_DIR / 'attribute_level_stats.csv'
    KG_GRID_MAP = KG_DIR / 'grid_mapping.csv'
    OUTPUT_DIR = PROJECT_ROOT / '05-最终方法' / '实验结果'
    BUFFER_M = 1000.0
    PROJECT_CRS = 'EPSG:32650'
    CENTROID_CRS = 'EPSG:4547'
    SPATIAL_BLOCK_M = 5000.0
    BACKGROUND_LOW_Q = 0.4
    BACKGROUND_HIGH_Q = 0.6
    A_MIN_BROKEN_GROUPS = 2
    B_ACTIVE_RISK_Q = 0.6
    BACKUP_RATIO = 0.5
    MIN_BACKUP_PER_CELL = 80
    A_OVERFLOW_BACKUP_RATIO = 2.0
    MIN_R7D = 0.1
    FLOOD_MONTHS = (4, 5, 6, 7, 8, 9)
    EXCLUDED_PROCESS_START = pd.Timestamp('2022-05-27')
    EXCLUDED_PROCESS_END = pd.Timestamp('2022-06-20')
    RANDOM_SEED = 42
STATIC_NUM_COLS = ['年平均NDVI', 'TWI', '平均高程', '平均坡度', '距河流距离', '距道路距离', '距断层距离', '河网密度', '年均降雨']
STATIC_CAT_COLS = ['地貌类型', '土地利用编码', '土壤二级分类编码', '地质岩性一级分类编码', '植被类型', '平均坡向_等级']
STATIC_FEATURE_COLS = STATIC_NUM_COLS + STATIC_CAT_COLS

def print_header(title: str) -> None:
    print('\n' + '=' * 116)
    print(title)
    print('=' * 116)

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda : handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def read_table(path: Path, required: Optional[Sequence[str]]=None) -> pd.DataFrame:
    return base.read_table(Path(path), required=required)
TYPE1_TRAIN_FILE_CANDIDATES = ('训练集_正负样本_带静态特征_带NDVI_带降雨.csv', '训练集_正负样本_带静态特征_带NDVI降雨.csv', '训练集_正负样本_带静态特征_带降雨.csv', '训练集_正负样本_带静态特征_带NDVI_带降雨.xlsx', '训练集_正负样本_带静态特征_带NDVI降雨.xlsx', '训练集_正负样本_带静态特征_带降雨.xlsx', '训练集_正负样本_带静态特征.csv', '训练集_正负样本_带静态特征.xlsx')

def _type1_train_path_rank(path: Path, root: Path) -> Tuple[int, int, int, str]:
    try:
        name_rank = TYPE1_TRAIN_FILE_CANDIDATES.index(path.name)
    except ValueError:
        name_rank = len(TYPE1_TRAIN_FILE_CANDIDATES)
    try:
        relative = path.relative_to(root)
        depth = len(relative.parts) - 1
    except ValueError:
        depth = 999
    lower_parts = {part.lower() for part in path.parts}
    auxiliary_penalty = 1 if lower_parts.intersection({'_runtime', '_checkpoints', 'calibration', 'models', '模型结果', '缓存'}) else 0
    return (name_rank, auxiliary_penalty, depth, str(path).lower())

def resolve_train_file(directory: Path) -> Path:
    root = Path(directory)
    if root.is_file():
        return root
    if not root.exists():
        raise FileNotFoundError(f'基准实验结果目录不存在：{root}')
    matches: List[Path] = []
    seen = set()
    for name in TYPE1_TRAIN_FILE_CANDIDATES:
        direct = root / name
        if direct.is_file() and direct not in seen:
            matches.append(direct)
            seen.add(direct)
    for name in TYPE1_TRAIN_FILE_CANDIDATES:
        for path in root.rglob(name):
            if path.is_file() and path not in seen:
                matches.append(path)
                seen.add(path)
    if not matches:
        for pattern in ('训练集*带静态特征*.csv', '训练集*带静态特征*.xlsx'):
            for path in root.rglob(pattern):
                if path.is_file() and path not in seen:
                    matches.append(path)
                    seen.add(path)
    if not matches:
        inventory = sorted((path for path in root.rglob('*') if path.is_file() and path.suffix.lower() in {'.csv', '.xlsx', '.xls'}))
        inventory_text = '\n'.join((str(path) for path in inventory[:50]))
        if len(inventory) > 50:
            inventory_text += f'\n... 其余{len(inventory) - 50}个表格文件省略'
        if not inventory_text:
            inventory_text = '（目录下没有CSV/XLSX表格文件）'
        raise FileNotFoundError(f'目录及其子目录中未找到基准实验Train：{root}；正式候选名={list(TYPE1_TRAIN_FILE_CANDIDATES)}\n实际发现的表格文件：\n{inventory_text}')
    matches.sort(key=lambda path: _type1_train_path_rank(path, root))
    selected = matches[0]
    print(f'[AUTO] 基准实验Train自动解析：{selected}')
    if len(matches) > 1:
        print(f'[AUTO] 共发现{len(matches)}个Train候选，已按文件名优先级、辅助目录惩罚和目录深度确定。')
    return selected

def resolve_type1_source(explicit_file: Optional[Path], explicit_dir: Optional[Path]) -> Path:
    if explicit_file is not None:
        path = Path(explicit_file)
        if not path.exists():
            raise FileNotFoundError(f'指定基准实验Train不存在：{path}')
        return path
    if explicit_dir is not None:
        return resolve_train_file(Path(explicit_dir))
    checked = []
    for directory in Defaults.TYPE1_RESULT_CANDIDATES:
        checked.append(str(directory))
        try:
            return resolve_train_file(directory)
        except FileNotFoundError:
            pass
    raise FileNotFoundError('未自动找到基准实验Train。请检查BASELINE_RESULT_DIR，或使用--type1-train-file/--type1-result-dir明确指定。\n' + '\n'.join(checked))

def extract_fixed_positive_type1(source_train: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    required = {UNIQUE_ID_COL, TIME_COL, LABEL_COL, NEG_TYPE_COL}
    missing = sorted(required - set(source_train.columns))
    if missing:
        raise KeyError(f'基准实验Train缺少字段：{missing}')
    frame = source_train.copy()
    frame[UNIQUE_ID_COL] = frame[UNIQUE_ID_COL].map(clean_id)
    frame[TIME_COL] = pd.to_datetime(frame[TIME_COL], errors='coerce').dt.normalize()
    frame[LABEL_COL] = pd.to_numeric(frame[LABEL_COL], errors='coerce')
    if frame[UNIQUE_ID_COL].eq('').any() or frame[TIME_COL].isna().any() or frame[LABEL_COL].isna().any():
        raise ValueError('基准实验Train存在空网格ID、日期或标签。')
    negative_type = frame[NEG_TYPE_COL].fillna('').astype(str)
    positive_mask = frame[LABEL_COL].eq(1)
    type2_mask = frame[LABEL_COL].eq(0) & negative_type.str.contains('Type2', case=False, regex=False)
    type1_mask = frame[LABEL_COL].eq(0) & ~type2_mask
    positive = frame.loc[positive_mask].copy().reset_index(drop=True)
    type1 = frame.loc[type1_mask].copy().reset_index(drop=True)
    if positive.empty or type1.empty:
        raise ValueError('基准实验Train未提取到Positive或Type1。')
    if len(type1) != len(positive):
        raise ValueError(f'基准实验Positive:Type1不是1:1：Positive={len(positive)}, Type1={len(type1)}')
    if type1[NEG_TYPE_COL].fillna('').astype(str).str.contains('Type2', case=False, regex=False).any():
        raise RuntimeError('固定Type1中仍混入Type2。')
    key_cols = [UNIQUE_ID_COL, TIME_COL]

    def duplicate_stats(data: pd.DataFrame, prefix: str) -> Dict[str, object]:
        counts = data.groupby(key_cols, dropna=False, sort=False).size()
        duplicated_groups = counts.loc[counts.gt(1)]
        return {f'{prefix}_unique_grid_date_count': int(len(counts)), f'{prefix}_duplicated_grid_date_group_count': int(len(duplicated_groups)), f'{prefix}_duplicate_excess_row_count': int((duplicated_groups - 1).sum()), f'{prefix}_max_grid_date_multiplicity': int(counts.max()) if len(counts) else 0}
    positive_keys = positive[key_cols].drop_duplicates().copy()
    type1_keys = type1[key_cols].drop_duplicates().copy()
    cross_overlap = positive_keys.merge(type1_keys, on=key_cols, how='inner', validate='one_to_one')
    if not cross_overlap.empty:
        preview = cross_overlap.head(20).copy()
        preview[TIME_COL] = pd.to_datetime(preview[TIME_COL]).dt.strftime('%Y-%m-%d')
        raise ValueError(f'基准Positive与Type1存在相同grid-date标签冲突：count={len(cross_overlap)}，示例=\n{preview.to_string(index=False)}')
    audit = {'positive_count': int(len(positive)), 'type1_count': int(len(type1)), 'discarded_baseline_type2_count': int(type2_mask.sum()), 'type1_negative_types': sorted(type1[NEG_TYPE_COL].fillna('').astype(str).unique().tolist()), 'type1_rule': 'provided_type1_source', 'positive_type1_ratio_verified': bool(len(type1) == len(positive)), 'positive_type1_exact_grid_date_overlap_count': int(len(cross_overlap)), **duplicate_stats(positive, 'positive'), **duplicate_stats(type1, 'type1')}
    return (positive, type1, audit)

def read_static_low_memory(path: Path) -> pd.DataFrame:
    path = Path(path)
    header = pd.read_excel(path, engine='openpyxl', nrows=0)
    header.columns = [str(column).replace('\ufeff', '').strip() for column in header.columns]
    id_source = UNIQUE_ID_COL if UNIQUE_ID_COL in header.columns else 'grid_id' if 'grid_id' in header.columns else None
    if id_source is None:
        raise KeyError(f'静态特征表缺少{UNIQUE_ID_COL}/grid_id')
    missing = [column for column in STATIC_FEATURE_COLS if column not in header.columns]
    if missing:
        raise KeyError(f'静态特征表缺少模型字段：{missing}')
    frame = pd.read_excel(path, engine='openpyxl', usecols=[id_source] + STATIC_FEATURE_COLS)
    frame.columns = [str(column).replace('\ufeff', '').strip() for column in frame.columns]
    if id_source != UNIQUE_ID_COL:
        frame = frame.rename(columns={id_source: UNIQUE_ID_COL})
    frame[UNIQUE_ID_COL] = frame[UNIQUE_ID_COL].map(clean_id)
    if frame[UNIQUE_ID_COL].eq('').any() or frame[UNIQUE_ID_COL].duplicated().any():
        raise ValueError('静态特征表网格ID存在空值或重复。')
    return frame[[UNIQUE_ID_COL] + STATIC_FEATURE_COLS].copy()

def structured_public_grid_ids(directory: Path) -> set[str]:
    ids: set[str] = set()
    for name in STRUCTURED_PUBLIC_FILES:
        frame = read_table(Path(directory) / name, required=[UNIQUE_ID_COL])
        ids.update((clean_id(value) for value in frame[UNIQUE_ID_COL]))
    ids.discard('')
    return ids

def copy_structured_public_files(source_dir: Path, output_dir: Path) -> pd.DataFrame:
    rows = []
    for name in STRUCTURED_PUBLIC_FILES:
        source = Path(source_dir) / name
        target = Path(output_dir) / name
        if not source.exists():
            raise FileNotFoundError(f'固定结构化公共文件不存在：{source}')
        source_hash = sha256_file(source)
        action = 'verified_existing'
        if not target.exists():
            shutil.copy2(source, target)
            action = 'copied_once'
        target_hash = sha256_file(target)
        if source_hash != target_hash:
            raise RuntimeError(f'固定结构化公共文件SHA256不一致，禁止覆盖：{name}')
        rows.append({'filename': name, 'source': str(source), 'target': str(target), 'source_sha256': source_hash, 'target_sha256': target_hash, 'byte_identical': True, 'action': action})
    return pd.DataFrame(rows)

def positive_r7d_thresholds(positive: pd.DataFrame) -> Dict[str, float]:
    missing = [column for column in RAIN_COLS if column not in positive.columns]
    if missing:
        raise KeyError(f'Positive缺少降雨列：{missing}')
    rain = positive[RAIN_COLS].apply(pd.to_numeric, errors='coerce')
    valid = rain.notna().all(axis=1)
    r7d = rain.loc[valid].sum(axis=1)
    if r7d.empty:
        raise ValueError('Positive没有完整R7d，无法学习降雨区间。')
    values = {'q25': float(r7d.quantile(0.25)), 'q50': float(r7d.quantile(0.5)), 'q75': float(r7d.quantile(0.75)), 'max': float(r7d.max()), 'count': int(len(r7d))}
    if not Defaults.MIN_R7D < values['q25'] <= values['q50'] <= values['q75'] <= values['max']:
        raise ValueError(f'Positive R7d阈值顺序异常：{values}')
    return values

def load_rain_thresholds(path: Path, positive: pd.DataFrame) -> Dict[str, float]:
    table = pd.read_csv(path, encoding='utf-8-sig', float_precision='round_trip')
    columns = ['q25', 'q50', 'q75', 'max', 'count']
    if len(table) != 1 or not set(columns).issubset(table.columns):
        raise ValueError('Threshold CSV must contain one row with q25,q50,q75,max,count.')
    values = {key: float(table.iloc[0][key]) for key in columns}
    if not np.isfinite(list(values.values())).all() or not Defaults.MIN_R7D < values['q25'] <= values['q50'] <= values['q75'] <= values['max']:
        raise ValueError('Invalid frozen rainfall thresholds.')
    actual_count = positive[RAIN_COLS].apply(pd.to_numeric, errors='coerce').notna().all(axis=1).sum()
    if values['count'] != int(actual_count):
        raise ValueError('Frozen threshold count differs from complete positive rainfall records.')
    values['count'] = int(values['count'])
    return values

class RainfallHistorySampler(base.RainfallBatchSampler):

    def _sample_day_array(self, date: pd.Timestamp, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        date = pd.Timestamp(date).normalize()
        path = self.tif_by_date.get(date)
        if path is None:
            return np.full(len(lon), np.nan, dtype=float)
        with rasterio.open(path) as src:
            coords = self._transform_coordinates(src.crs, lon, lat)
            xs = np.asarray([pair[0] for pair in coords], dtype=float)
            ys = np.asarray([pair[1] for pair in coords], dtype=float)
            inverse = ~src.transform
            cols = np.floor(inverse.a * xs + inverse.b * ys + inverse.c).astype(int)
            rows = np.floor(inverse.d * xs + inverse.e * ys + inverse.f).astype(int)
            values = np.full(len(lon), np.nan, dtype=float)
            valid = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
            if valid.any():
                raster = src.read(1, masked=False)
                values[valid] = np.asarray(raster[rows[valid], cols[valid]], dtype=float)
            if src.nodata is not None:
                values[np.isclose(values, float(src.nodata), equal_nan=True)] = np.nan
            values[~np.isfinite(values)] = np.nan
            values[values < 0] = np.nan
            return values

    def sample_r7d_history(self, candidates: pd.DataFrame, end_dates: Sequence[pd.Timestamp], progress_every: int=250) -> np.ndarray:
        end_dates = [pd.Timestamp(value).normalize() for value in end_dates]
        needed_dates = sorted({date - timedelta(days=offset) for date in end_dates for offset in range(7)})
        date_to_daily_index = {date: index for (index, date) in enumerate(needed_dates)}
        lon = pd.to_numeric(candidates[LON_COL], errors='coerce').to_numpy(float)
        lat = pd.to_numeric(candidates[LAT_COL], errors='coerce').to_numpy(float)
        if not np.isfinite(lon).all() or not np.isfinite(lat).all():
            raise ValueError('降雨候选队列存在无效经纬度。')
        r7d = np.zeros((len(candidates), len(end_dates)), dtype=np.float32)
        complete = np.ones((len(candidates), len(end_dates)), dtype=bool)
        dependent_end_positions: Dict[pd.Timestamp, List[int]] = {}
        for (end_position, end_date) in enumerate(end_dates):
            for offset in range(7):
                daily_date = end_date - timedelta(days=offset)
                dependent_end_positions.setdefault(daily_date, []).append(end_position)
        for (index, date) in enumerate(needed_dates):
            values = self._sample_day_array(date, lon, lat).astype(np.float32)
            finite = np.isfinite(values)
            safe_values = np.nan_to_num(values, nan=0.0).astype(np.float32)
            for end_position in dependent_end_positions.get(date, []):
                r7d[:, end_position] += safe_values
                complete[:, end_position] &= finite
            if progress_every > 0 and ((index + 1) % progress_every == 0 or index + 1 == len(needed_dates)):
                print(f'   历史逐日降雨读取：{index + 1}/{len(needed_dates)}')
        r7d[~complete] = np.nan
        del complete
        gc.collect()
        return r7d

    def attach_selected_daily_rain(self, selected: pd.DataFrame) -> pd.DataFrame:
        out = selected.copy().reset_index(drop=True)
        out[TIME_COL] = pd.to_datetime(out[TIME_COL], errors='coerce').dt.normalize()
        if out[TIME_COL].isna().any():
            raise ValueError('已选Type2存在空日期。')
        lon = pd.to_numeric(out[LON_COL], errors='coerce').to_numpy(float)
        lat = pd.to_numeric(out[LAT_COL], errors='coerce').to_numpy(float)
        for (offset, column) in enumerate(RAIN_COLS):
            result = np.full(len(out), np.nan, dtype=float)
            actual_dates = out[TIME_COL] - pd.to_timedelta(offset, unit='D')
            for (actual_date, index_values) in actual_dates.groupby(actual_dates).groups.items():
                indices = np.asarray(list(index_values), dtype=int)
                result[indices] = self._sample_day_array(pd.Timestamp(actual_date), lon[indices], lat[indices])
            out[column] = result
        rain = out[RAIN_COLS].apply(pd.to_numeric, errors='coerce')
        if rain.isna().any(axis=1).any():
            raise ValueError(f'最终Type2逐日降雨存在缺失：{int(rain.isna().any(axis=1).sum())}')
        recalculated = rain.sum(axis=1).to_numpy(float)
        stored = pd.to_numeric(out['R7d'], errors='coerce').to_numpy(float)
        if not np.allclose(recalculated, stored, atol=0.0001, rtol=1e-05):
            raise RuntimeError('最终Type2逐日降雨之和与匹配阶段R7d不一致。')
        return out

def configure_support(args: argparse.Namespace, output_dir: Path) -> None:
    base.configure_kg_support(args, output_dir)
    kg_support.config.TYPE2_NEG_TYPE = TYPE2_NEGATIVE_TYPE
    kg_support.config.TYPE2_SELECTION_MODE = FINAL_VARIANT
    support_outputs = {'TYPE2_CANDIDATE_POOL_CSV': 'Type2_KG背景空间候选池_support.csv', 'TYPE2_DIAG_CSV': 'Type2_KG背景R_C_NE指标支持诊断.csv', 'TYPE2_THRESHOLD_JSON': 'Type2_KG背景指标支持信息.json'}
    for (field, filename) in support_outputs.items():
        setattr(kg_support.config, field, str(output_dir / filename))

def load_grid(args: argparse.Namespace) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    grid = gpd.read_file(args.grid_shp, encoding='gbk')
    if UNIQUE_ID_COL not in grid.columns and 'grid_id' in grid.columns:
        grid = grid.rename(columns={'grid_id': UNIQUE_ID_COL})
    if UNIQUE_ID_COL not in grid.columns:
        raise KeyError(f'网格SHP缺少{UNIQUE_ID_COL}/grid_id')
    grid[UNIQUE_ID_COL] = grid[UNIQUE_ID_COL].map(clean_id)
    if grid[UNIQUE_ID_COL].eq('').any() or grid[UNIQUE_ID_COL].duplicated().any():
        raise ValueError('网格SHP的unique_id存在空值或重复。')
    grid = base.ensure_grid_lonlat_from_geometry(grid, args.centroid_crs)
    projected = kg_support.ensure_projected_centroids(grid, args.project_crs)
    lookup = kg_support.prepare_grid_lookup(projected)
    return (grid, projected, lookup)

def fit_c1_active_risk_thresholds(train_candidates: pd.DataFrame, active_q: float) -> Dict[str, float]:
    if not 0.0 < float(active_q) < 1.0:
        raise ValueError(f'active_q必须位于(0,1)：{active_q}')
    thresholds: Dict[str, float] = {}
    for group in MECHANISM_GROUPS:
        column = f'{group}_risk_norm'
        if column not in train_candidates.columns:
            raise KeyError(f'缺少机制风险字段：{column}')
        values = pd.to_numeric(train_candidates[column], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            raise ValueError(f'机制风险字段无有效Train值：{column}')
        thresholds[group] = float(values.quantile(float(active_q)))
    return thresholds

def annotate_c1_mechanism_roles(candidates: pd.DataFrame, active_risk_thresholds: Mapping[str, float], min_broken_groups: int=2) -> pd.DataFrame:
    if int(min_broken_groups) < 2:
        raise ValueError('A臂至少需要一个核心断裂和一个放大断裂，min_broken_groups不能小于2。')
    missing_thresholds = sorted(set(MECHANISM_GROUPS) - set(active_risk_thresholds))
    if missing_thresholds:
        raise KeyError(f'缺少风险活跃阈值：{missing_thresholds}')
    out = candidates.copy().reset_index(drop=True)
    required_base = {UNIQUE_ID_COL, 'background_risk_level', 'neighbor_gate_pass'}
    missing_base = sorted(required_base - set(out.columns))
    if missing_base:
        raise KeyError(f'C1机制角色判定缺少字段：{missing_base}')
    for group in MECHANISM_GROUPS:
        for suffix in ('risk_norm', 'risk_raw', 'counter_norm', 'counter_raw', 'broken'):
            column = f'{group}_{suffix}'
            if column not in out.columns:
                raise KeyError(f'C1机制角色判定缺少字段：{column}')
        risk_norm = pd.to_numeric(out[f'{group}_risk_norm'], errors='coerce').fillna(-np.inf)
        risk_raw = pd.to_numeric(out[f'{group}_risk_raw'], errors='coerce').fillna(0.0)
        out[f'{group}_risk_active_threshold'] = float(active_risk_thresholds[group])
        out[f'{group}_risk_active'] = risk_norm.ge(float(active_risk_thresholds[group])) & risk_raw.gt(0.0)
        out[f'{group}_broken'] = out[f'{group}_broken'].fillna(False).astype(bool)
    out['c1_core_broken_pass'] = out[[f'{g}_broken' for g in CORE_GROUPS]].any(axis=1)
    out['c1_amplifying_broken_pass'] = out[[f'{g}_broken' for g in AMPLIFYING_GROUPS]].any(axis=1)
    out['c1_broken_group_count'] = out[[f'{g}_broken' for g in MECHANISM_GROUPS]].sum(axis=1).astype(int)
    out['c1_core_risk_active_pass'] = out[[f'{g}_risk_active' for g in CORE_GROUPS]].any(axis=1)
    out['c1_amplifying_risk_active_pass'] = out[[f'{g}_risk_active' for g in AMPLIFYING_GROUPS]].any(axis=1)
    out['c1_active_risk_group_count'] = out[[f'{g}_risk_active' for g in MECHANISM_GROUPS]].sum(axis=1).astype(int)
    neighbor_pass = out['neighbor_gate_pass'].fillna(False).astype(bool)
    low_background = out['background_risk_level'].astype(str).eq('L')
    mid_high_background = out['background_risk_level'].astype(str).isin(('M', 'H'))
    out['c1_a_role_eligible'] = low_background & out['c1_core_broken_pass'] & out['c1_amplifying_broken_pass'] & out['c1_broken_group_count'].ge(int(min_broken_groups)) & neighbor_pass
    out['c1_b_role_eligible'] = mid_high_background & out['c1_core_risk_active_pass'] & out['c1_amplifying_risk_active_pass']
    if (out['c1_a_role_eligible'] & out['c1_b_role_eligible']).any():
        raise RuntimeError('同一候选同时满足C1 A/B臂资格，背景层定义存在冲突。')

    def groups_as_text(row: pd.Series, groups: Sequence[str], suffix: str) -> str:
        selected = [group for group in groups if bool(row[f'{group}_{suffix}'])]
        return ';'.join(selected)
    out['c1_broken_groups'] = out.apply(lambda row: groups_as_text(row, MECHANISM_GROUPS, 'broken'), axis=1)
    out['c1_core_broken_groups'] = out.apply(lambda row: groups_as_text(row, CORE_GROUPS, 'broken'), axis=1)
    out['c1_amplifying_broken_groups'] = out.apply(lambda row: groups_as_text(row, AMPLIFYING_GROUPS, 'broken'), axis=1)
    out['c1_active_risk_groups'] = out.apply(lambda row: groups_as_text(row, MECHANISM_GROUPS, 'risk_active'), axis=1)
    out['c1_core_active_risk_groups'] = out.apply(lambda row: groups_as_text(row, CORE_GROUPS, 'risk_active'), axis=1)
    out['c1_amplifying_active_risk_groups'] = out.apply(lambda row: groups_as_text(row, AMPLIFYING_GROUPS, 'risk_active'), axis=1)

    def labels_from_codes(value: object) -> str:
        codes = [token for token in str(value).split(';') if token]
        return ';'.join((MECHANISM_GROUP_LABELS.get(code, code) for code in codes))
    for (source_col, label_col) in (('c1_broken_groups', 'c1_broken_group_labels'), ('c1_core_broken_groups', 'c1_core_broken_group_labels'), ('c1_amplifying_broken_groups', 'c1_amplifying_broken_group_labels'), ('c1_active_risk_groups', 'c1_active_risk_group_labels'), ('c1_core_active_risk_groups', 'c1_core_active_risk_group_labels'), ('c1_amplifying_active_risk_groups', 'c1_amplifying_active_risk_group_labels')):
        out[label_col] = out[source_col].map(labels_from_codes)

    def key_group(row: pd.Series, groups: Sequence[str], mask_suffix: str, score_suffix: str) -> str:
        eligible = [g for g in groups if bool(row[f'{g}_{mask_suffix}'])]
        if not eligible:
            return ''
        return max(eligible, key=lambda g: float(pd.to_numeric(pd.Series([row[f'{g}_{score_suffix}']]), errors='coerce').fillna(-np.inf).iloc[0]))
    out['c1_key_counter_group'] = out.apply(lambda row: key_group(row, MECHANISM_GROUPS, 'broken', 'counter_norm'), axis=1)
    out['c1_key_risk_group'] = out.apply(lambda row: key_group(row, MECHANISM_GROUPS, 'risk_active', 'risk_norm'), axis=1)
    out['c1_key_counter_group_label'] = out['c1_key_counter_group'].map(lambda value: MECHANISM_GROUP_LABELS.get(str(value), str(value)) if str(value) else '')
    out['c1_key_risk_group_label'] = out['c1_key_risk_group'].map(lambda value: MECHANISM_GROUP_LABELS.get(str(value), str(value)) if str(value) else '')
    out['c1_role_eligibility'] = 'INELIGIBLE'
    out.loc[out['c1_a_role_eligible'], 'c1_role_eligibility'] = 'A_TRIGGER_COUNTERFACTUAL_ELIGIBLE'
    out.loc[out['c1_b_role_eligible'], 'c1_role_eligibility'] = 'B_BACKGROUND_COUNTERFACTUAL_ELIGIBLE'
    out['c1_role_rule'] = 'not_eligible'
    out.loc[out['c1_a_role_eligible'], 'c1_role_rule'] = 'L_background+core_break+amplifying_break+broken_count_ge_min+neighbor_gate'
    out.loc[out['c1_b_role_eligible'], 'c1_role_rule'] = 'M_or_H_background+core_risk_active+amplifying_risk_active'

    def explain(row: pd.Series) -> str:
        if bool(row['c1_a_role_eligible']):
            core = row['c1_core_broken_group_labels'] or '未记录'
            amp = row['c1_amplifying_broken_group_labels'] or '未记录'
            key = row['c1_key_counter_group_label'] or '未记录'
            return f'触发反事实候选：KG判定为低背景；核心机制断裂={core}；放大机制断裂={amp}；关键反证机制={key}；邻域暴露门控通过。'
        if bool(row['c1_b_role_eligible']):
            core = row['c1_core_active_risk_group_labels'] or '未记录'
            amp = row['c1_amplifying_active_risk_group_labels'] or '未记录'
            key = row['c1_key_risk_group_label'] or '未记录'
            return f"背景反事实候选：KG判定为{row['background_risk_level']}背景；核心活跃机制={core}；放大活跃机制={amp}；关键风险机制={key}。"
        return '未通过C1机制角色资格；仅保留在完整候选池审计中。'
    out['counterfactual_explanation'] = out.apply(explain, axis=1)
    out['kg_mechanism_role_eligibility_used'] = True
    return out

def build_kg_background_candidates(args: argparse.Namespace, positive: pd.DataFrame, master_positive: pd.DataFrame, public_ids: set[str], grid_projected: gpd.GeoDataFrame, grid_lookup: pd.DataFrame, output_dir: Path) -> Tuple[pd.DataFrame, Mapping[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print_header('[2/7] 构建全部合格异网格并计算KG背景证据')
    global_ids = set(master_positive[UNIQUE_ID_COL].astype(str)) | set(positive[UNIQUE_ID_COL].astype(str))
    empty = pd.DataFrame(columns=[UNIQUE_ID_COL, LON_COL, LAT_COL, TIME_COL])
    (safe_pool, buffer_stats) = kg_support.build_global_safe_pool_from_datasets(positive, master_positive, empty, grid_projected, global_ids)
    safe_pool[UNIQUE_ID_COL] = safe_pool[UNIQUE_ID_COL].map(clean_id)
    before_public = len(safe_pool)
    safe_pool = safe_pool.loc[~safe_pool[UNIQUE_ID_COL].isin(public_ids)].copy().reset_index(drop=True)
    if safe_pool.empty:
        raise ValueError('排除固定结构化公共评价网格后，Type2空间候选为空。')
    edge_df = kg_support.load_kg_edge_df()
    structures = kg_support.extract_graph_structures(edge_df)
    grid_mapping = read_table(args.kg_grid_map, required=[UNIQUE_ID_COL, 'grid_uri'])
    kg_support.configure_grid_uri_lookup_from_mapping(grid_mapping, id_col=UNIQUE_ID_COL, uri_col='grid_uri', graph_grid_uris=structures['grid_attrs'].keys())
    attr_stats = read_table(args.kg_attr_stats)
    (type2_model, raw_pool, enriched_pool, _old_gate_pool) = kg_support.build_train_type2_models(train_pos_df=positive, safe_pool_df=safe_pool, grid_lookup_df=grid_lookup, structures=structures, attr_stats_df=attr_stats)
    if enriched_pool.empty:
        raise ValueError('KG增强后的全部异网格候选为空。')
    scored = enriched_pool.copy().reset_index(drop=True)
    scored[UNIQUE_ID_COL] = scored[UNIQUE_ID_COL].map(clean_id)
    lookup_cols = [column for column in (UNIQUE_ID_COL, LON_COL, LAT_COL, 'x_m', 'y_m') if column in grid_lookup.columns]
    scored = base.merge_grid_lookup_columns(scored, grid_lookup, lookup_cols)
    attribute_group_map = build_attribute_group_map_from_stats(attr_stats)
    group_evidence = compute_mechanism_evidence(candidate_ids=scored[UNIQUE_ID_COL], grid_id_to_uri=kg_support.grid_id_to_uri, grid_attrs=structures['grid_attrs'], attr_iv_map=type2_model['attr_iv_map'], pair_iv_map=type2_model['pair_iv_map'], attribute_group_map=attribute_group_map)
    group_evidence = group_evidence.merge(scored[[UNIQUE_ID_COL, 'neighbor_exposure_norm']], on=UNIQUE_ID_COL, how='left', validate='one_to_one')
    mechanism_model = fit_mechanism_model(group_evidence, risk_low_q=float(args.background_low_q), counter_high_q=float(args.background_high_q), neighbor_max_q=float(args.background_high_q))
    group_evidence = apply_noncompensatory_gate(group_evidence, mechanism_model, min_broken_groups=int(args.a_min_broken_groups))
    extra_cols = [column for column in group_evidence.columns if column != UNIQUE_ID_COL and column not in scored.columns]
    scored = scored.merge(group_evidence[[UNIQUE_ID_COL] + extra_cols], on=UNIQUE_ID_COL, how='left', validate='one_to_one')
    scored = add_dominant_mechanisms(scored, MECHANISM_GROUPS)
    scored = add_spatial_blocks(scored, block_size_m=float(args.spatial_block_m))
    thresholds = fit_background_risk_thresholds(scored, low_q=float(args.background_low_q), high_q=float(args.background_high_q))
    scored = assign_background_risk_levels(scored, thresholds)
    active_risk_thresholds = fit_c1_active_risk_thresholds(scored, active_q=float(args.b_active_risk_q))
    scored = annotate_c1_mechanism_roles(scored, active_risk_thresholds=active_risk_thresholds, min_broken_groups=int(args.a_min_broken_groups))
    scored.to_csv(output_dir / 'Type2_C1_KG机制角色完整候选池_Train.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([thresholds.to_dict()]).to_csv(output_dir / 'Type2_KG背景风险分层冻结阈值.csv', index=False, encoding='utf-8-sig')
    mechanism_threshold_row = {'a_min_broken_groups': int(args.a_min_broken_groups), 'a_break_risk_low_q': float(args.background_low_q), 'a_break_counter_high_q': float(args.background_high_q), 'a_neighbor_max_q': float(args.background_high_q), 'a_neighbor_threshold': float(mechanism_model.get('neighbor_threshold', np.nan)), 'b_active_risk_q': float(args.b_active_risk_q), **{f'{group}_a_break_risk_threshold': float(mechanism_model['groups'][group]['risk_threshold']) for group in MECHANISM_GROUPS}, **{f'{group}_a_break_counter_threshold': float(mechanism_model['groups'][group]['counter_threshold']) for group in MECHANISM_GROUPS}, **{f'{group}_b_active_risk_threshold': float(value) for (group, value) in active_risk_thresholds.items()}}
    pd.DataFrame([mechanism_threshold_row]).to_csv(output_dir / 'Type2_C1_KG机制角色冻结阈值.csv', index=False, encoding='utf-8-sig')
    risk_summary = scored.groupby('background_risk_level', dropna=False).agg(grid_count=(UNIQUE_ID_COL, 'nunique'), risk_mean=('risk_closure_norm', 'mean'), counter_mean=('counter_evidence_norm', 'mean'), neighbor_mean=('neighbor_exposure_norm', 'mean'), risk_mechanism_count=('dominant_risk_mechanism', 'nunique'), stability_mechanism_count=('dominant_stability_mechanism', 'nunique'), spatial_block_count=('spatial_block', 'nunique'), a_role_eligible_count=('c1_a_role_eligible', 'sum'), b_role_eligible_count=('c1_b_role_eligible', 'sum')).reset_index()
    risk_summary.to_csv(output_dir / 'Type2_KG背景风险分层统计.csv', index=False, encoding='utf-8-sig')
    buffer_audit = pd.DataFrame([{**buffer_stats, 'before_public_exclusion': before_public, 'after_public_exclusion': len(safe_pool)}])
    buffer_audit.to_csv(output_dir / 'Type2_空间候选排除审计.csv', index=False, encoding='utf-8-sig')
    role_capacity = scored.groupby(['background_risk_level', 'c1_role_eligibility'], dropna=False).size().rename('candidate_count').reset_index()
    role_capacity.to_csv(output_dir / 'Type2_C1_KG机制角色资格容量审计.csv', index=False, encoding='utf-8-sig')
    return (scored, type2_model, pd.DataFrame([thresholds.to_dict()]), pd.DataFrame([mechanism_threshold_row]), buffer_audit)

def namespace_seed(seed: int, namespace: str) -> int:
    digest = hashlib.sha256(f'{int(seed)}::{namespace}'.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], byteorder='little', signed=False) % (2 ** 32 - 1)

def _random_take(pool: pd.DataFrame, count: int, seed: int, namespace: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    count = int(count)
    if count < 0:
        raise ValueError(f'count不能为负数：{count}')
    if len(pool) < count:
        raise ValueError(f'随机网格池容量不足：namespace={namespace}, required={count}, available={len(pool)}')
    rng = np.random.default_rng(namespace_seed(seed, namespace))
    order = rng.permutation(len(pool))
    selected = pool.iloc[order[:count]].copy().reset_index(drop=True)
    remaining = pool.iloc[order[count:]].copy().reset_index(drop=True)
    selected['random_selection_order'] = np.arange(1, len(selected) + 1, dtype=int)
    selected['random_selection_namespace'] = namespace
    return (selected, remaining)

def _even_split(total: int, labels: Sequence[str]) -> Dict[str, int]:
    total = int(total)
    labels = tuple(labels)
    if total < 0:
        raise ValueError(f'total不能为负数：{total}')
    if not labels:
        raise ValueError('labels不能为空。')
    (base_count, remainder) = divmod(total, len(labels))
    return {label: int(base_count + (1 if index < remainder else 0)) for (index, label) in enumerate(labels)}

def split_c1_dual_arm_quotas(positive_count: int) -> Dict[str, int]:
    n = int(positive_count)
    if n <= 0:
        raise ValueError(f'positive_count必须大于0：{n}')
    b = _even_split(n, C1_B_STRATA)
    quotas = {C1_ARM_A: n, **b}
    if sum(quotas.values()) != 2 * n:
        raise RuntimeError(f'C1配额总数错误：quotas={quotas}, expected={2 * n}')
    return quotas

def _annotate_stratum(frame: pd.DataFrame, stratum: str) -> pd.DataFrame:
    if stratum not in C1_ACTIVE_STRATA:
        raise ValueError(f'未知C1内部层：{stratum}')
    out = frame.copy().reset_index(drop=True)
    out['type2_cell'] = stratum
    out['type2_internal_stratum'] = stratum
    if stratum == C1_ARM_A:
        if not out['c1_a_role_eligible'].fillna(False).astype(bool).all():
            raise RuntimeError('A臂队列混入未通过KG机制断裂资格的候选。')
        out['type2_arm'] = 'A_TRIGGER_COUNTERFACTUAL'
        out['type2_scene'] = 'KG_MECHANISM_BROKEN_BACKGROUND_WITH_STRONGER_RAIN'
        out['target_rainfall_level'] = 'Q25_TO_POSITIVE_MAX'
        out['grid_selection_mechanism_role'] = 'hard_eligibility_core_and_amplifying_break_with_neighbor_gate'
        out['grid_selection_mechanism'] = out['c1_key_counter_group'].replace('', 'missing')
    else:
        if not out['c1_b_role_eligible'].fillna(False).astype(bool).all():
            raise RuntimeError('B臂队列混入未通过KG核心+放大风险活跃资格的候选。')
        out['type2_arm'] = 'B_BACKGROUND_COUNTERFACTUAL'
        out['type2_scene'] = 'KG_MECHANISM_ACTIVE_BACKGROUND_WITH_WEAK_RAIN'
        out['target_rainfall_level'] = 'LOW_0P1_Q25'
        out['grid_selection_mechanism_role'] = 'hard_eligibility_core_and_amplifying_risk_active'
        out['grid_selection_mechanism'] = out['c1_key_risk_group'].replace('', 'missing')
    out['grid_selection_strategy'] = 'fixed_seed_random_within_kg_mechanism_role_eligible_pool'
    out['kg_mechanism_role_used_for_selection'] = True
    return out

def build_grid_queues(candidates: pd.DataFrame, positive_count: int, backup_ratio: float, min_backup_per_cell: int, a_overflow_backup_ratio: float, seed: int, output_dir: Path) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    print_header('[3/7] Selecting Type 2 candidate grids')
    if candidates[UNIQUE_ID_COL].duplicated().any():
        raise ValueError('完整KG背景候选池存在重复网格，禁止继续选择。')
    if backup_ratio < 0:
        raise ValueError('backup_ratio不能为负数。')
    if a_overflow_backup_ratio < 0:
        raise ValueError('a_overflow_backup_ratio不能为负数。')
    quotas = split_c1_dual_arm_quotas(int(positive_count))
    low = candidates.loc[candidates['background_risk_level'].eq('L') & candidates['c1_a_role_eligible'].fillna(False).astype(bool)].copy().reset_index(drop=True)
    medium = candidates.loc[candidates['background_risk_level'].eq('M') & candidates['c1_b_role_eligible'].fillna(False).astype(bool)].copy().reset_index(drop=True)
    high = candidates.loc[candidates['background_risk_level'].eq('H') & candidates['c1_b_role_eligible'].fillna(False).astype(bool)].copy().reset_index(drop=True)
    capacity = {C1_ARM_A: int(len(low)), C1_STRATUM_B_M: int(len(medium)), C1_STRATUM_B_H: int(len(high))}
    for (stratum, required) in quotas.items():
        if capacity[stratum] < int(required):
            raise ValueError(f'C1严格KG机制资格池容量不足：stratum={stratum}, required={required}, available={capacity[stratum]}。禁止从机制资格失败候选或其他背景层回退补足。')
    (a_initial, low_remaining) = _random_take(low, quotas[C1_ARM_A], seed, 'C1-A-initial-random')
    (bm_initial, medium_remaining) = _random_take(medium, quotas[C1_STRATUM_B_M], seed, 'C1-BM-initial-random')
    (bh_initial, high_remaining) = _random_take(high, quotas[C1_STRATUM_B_H], seed, 'C1-BH-initial-random')
    initial_by_stratum = {C1_ARM_A: _annotate_stratum(a_initial, C1_ARM_A), C1_STRATUM_B_M: _annotate_stratum(bm_initial, C1_STRATUM_B_M), C1_STRATUM_B_H: _annotate_stratum(bh_initial, C1_STRATUM_B_H)}
    queues: Dict[str, pd.DataFrame] = {}
    backup_parts: List[pd.DataFrame] = []
    remaining_by_stratum = {C1_ARM_A: low_remaining, C1_STRATUM_B_M: medium_remaining, C1_STRATUM_B_H: high_remaining}
    for stratum in C1_ACTIVE_STRATA:
        nominal = max(int(min_backup_per_cell), int(math.ceil(quotas[stratum] * float(backup_ratio))))
        overflow = int(math.ceil(quotas[stratum] * float(a_overflow_backup_ratio))) if stratum == C1_ARM_A else 0
        desired_backup = int(nominal + overflow)
        available_backup = int(len(remaining_by_stratum[stratum]))
        actual_backup = int(min(desired_backup, available_backup))
        (backup, remaining) = _random_take(remaining_by_stratum[stratum], actual_backup, seed, f'C1-backup-{stratum}')
        remaining_by_stratum[stratum] = remaining
        backup = _annotate_stratum(backup, stratum)
        actual_nominal = int(min(nominal, actual_backup))
        actual_overflow = int(max(0, actual_backup - actual_nominal))
        backup['backup_capacity_stage'] = 'nominal'
        if actual_overflow > 0:
            backup.loc[backup.index >= actual_nominal, 'backup_capacity_stage'] = 'overflow_reserve'
        backup['desired_backup_count_for_cell'] = int(desired_backup)
        backup['actual_backup_count_for_cell'] = int(actual_backup)
        backup['backup_capacity_shortfall'] = int(desired_backup - actual_backup)
        backup['nominal_backup_count_for_cell'] = int(actual_nominal)
        backup['overflow_backup_count_for_cell'] = int(actual_overflow)
        backup['grid_selection_stage'] = 'backup'
        initial = initial_by_stratum[stratum].copy().reset_index(drop=True)
        initial['grid_selection_stage'] = 'initial'
        initial['backup_capacity_stage'] = 'not_applicable'
        initial['desired_backup_count_for_cell'] = int(desired_backup)
        initial['actual_backup_count_for_cell'] = int(actual_backup)
        initial['backup_capacity_shortfall'] = int(desired_backup - actual_backup)
        initial['nominal_backup_count_for_cell'] = int(actual_nominal)
        initial['overflow_backup_count_for_cell'] = int(actual_overflow)
        initial['grid_priority'] = np.arange(1, len(initial) + 1, dtype=int)
        backup['grid_priority'] = np.arange(len(initial) + 1, len(initial) + len(backup) + 1, dtype=int)
        initial_by_stratum[stratum] = initial.copy()
        queue = pd.concat([initial, backup], ignore_index=True, sort=False)
        if queue[UNIQUE_ID_COL].duplicated().any():
            raise RuntimeError(f'C1内部层{stratum}队列出现重复网格。')
        queues[stratum] = queue
        backup_parts.append(backup)
    initial_all = pd.concat([initial_by_stratum[stratum] for stratum in C1_ACTIVE_STRATA], ignore_index=True, sort=False)
    backup_all = pd.concat(backup_parts, ignore_index=True, sort=False)
    combined = pd.concat([initial_all, backup_all], ignore_index=True, sort=False)
    if combined[UNIQUE_ID_COL].duplicated().any():
        duplicated = combined.loc[combined[UNIQUE_ID_COL].duplicated(keep=False), [UNIQUE_ID_COL, 'type2_internal_stratum']]
        raise RuntimeError(f'C1不同内部层之间出现重复网格：\n{duplicated.head(20)}')
    observed = initial_all['type2_internal_stratum'].value_counts().to_dict()
    if observed != quotas:
        raise RuntimeError(f'C1初始配额错误：observed={observed}, expected={quotas}')
    arm_counts = initial_all['type2_arm'].value_counts().to_dict()
    expected_arm = {'A_TRIGGER_COUNTERFACTUAL': int(positive_count), 'B_BACKGROUND_COUNTERFACTUAL': int(positive_count)}
    if arm_counts != expected_arm:
        raise RuntimeError(f'C1双臂数量错误：observed={arm_counts}, expected={expected_arm}')
    initial_all.to_csv(output_dir / 'Type2_C1双臂_初始固定网格名单.csv', index=False, encoding='utf-8-sig')
    backup_all.to_csv(output_dir / 'Type2_C1双臂_同层候补网格名单.csv', index=False, encoding='utf-8-sig')
    rows = []
    for stratum in C1_ACTIVE_STRATA:
        cell_backup = backup_all.loc[backup_all['type2_internal_stratum'].eq(stratum)]
        rows.append({'type2_internal_stratum': stratum, 'type2_arm': initial_by_stratum[stratum]['type2_arm'].iloc[0], 'target_count': int(quotas[stratum]), 'initial_count': int(initial_all['type2_internal_stratum'].eq(stratum).sum()), 'backup_count': int(len(cell_backup)), 'desired_backup_count': int(initial_by_stratum[stratum]['desired_backup_count_for_cell'].iloc[0]), 'backup_capacity_shortfall': int(initial_by_stratum[stratum]['backup_capacity_shortfall'].iloc[0]), 'nominal_backup_count': int(cell_backup['backup_capacity_stage'].eq('nominal').sum()), 'overflow_backup_count': int(cell_backup['backup_capacity_stage'].eq('overflow_reserve').sum()), 'mechanism_role_used_for_selection': bool(initial_all['kg_mechanism_role_used_for_selection'].all()) if 'kg_mechanism_role_used_for_selection' in initial_all else True, 'candidate_role_capacity': int(capacity[stratum]), 'cross_role_or_background_fallback_allowed': False})
    pd.DataFrame(rows).to_csv(output_dir / 'Type2_C1双臂_内部层配额与候补容量.csv', index=False, encoding='utf-8-sig')
    return (queues, initial_all, backup_all)

def _valid_date_positions_for_stratum(stratum: str, r7d_values: np.ndarray, q25: float, positive_max: float, min_r7d: float) -> np.ndarray:
    values = np.asarray(r7d_values, dtype=float)
    finite = np.isfinite(values)
    if stratum == C1_ARM_A:
        mask = finite & (values >= float(q25)) & (values <= float(positive_max))
    elif stratum in C1_B_STRATA:
        mask = finite & (values > float(min_r7d)) & (values < float(q25))
    else:
        raise ValueError(f'未知C1内部层：{stratum}')
    return np.flatnonzero(mask)

def _choose_balanced_date_position(valid_positions: np.ndarray, dates: Sequence[pd.Timestamp], date_counts: Counter, year_counts: Counter, month_counts: Counter, rng: np.random.Generator) -> int:
    if len(valid_positions) == 0:
        raise ValueError('valid_positions不能为空。')
    tie = rng.random(len(valid_positions))
    scored = []
    for (random_value, position) in zip(tie, valid_positions):
        date = pd.Timestamp(dates[int(position)]).normalize()
        scored.append((int(date_counts[date]), int(year_counts[date.year]), int(month_counts[date.month]), float(random_value), int(position)))
    return int(min(scored)[-1])

def _select_stratum_with_replacements(queue: pd.DataFrame, target_count: int, dates: Sequence[pd.Timestamp], r7d_matrix: np.ndarray, stratum: str, q25: float, positive_max: float, min_r7d: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    target_count = int(target_count)
    if len(queue) < target_count:
        raise ValueError(f'{stratum}队列容量不足：target={target_count}, queue={len(queue)}')
    if np.asarray(r7d_matrix).shape != (len(queue), len(dates)):
        raise ValueError(f'{stratum} R7d矩阵形状错误：actual={np.asarray(r7d_matrix).shape}, expected={(len(queue), len(dates))}')
    rng = np.random.default_rng(namespace_seed(seed, f'C1-date-{stratum}'))
    date_counts: Counter = Counter()
    year_counts: Counter = Counter()
    month_counts: Counter = Counter()
    selected_rows = []
    audit_rows = []
    backup_cursor = target_count
    for slot in range(target_count):
        candidate_indices = [slot]
        selected_index: Optional[int] = None
        selected_positions = np.array([], dtype=int)
        while candidate_indices:
            candidate_index = candidate_indices.pop(0)
            valid_positions = _valid_date_positions_for_stratum(stratum, r7d_matrix[candidate_index], q25=q25, positive_max=positive_max, min_r7d=min_r7d)
            if len(valid_positions) > 0:
                selected_index = int(candidate_index)
                selected_positions = valid_positions
                break
            if backup_cursor < len(queue):
                candidate_indices.append(backup_cursor)
                backup_cursor += 1
        if selected_index is None:
            raise RuntimeError(f'{stratum}无法完成日期匹配：slot={slot + 1}, target={target_count}, queue={len(queue)}, backups_consumed={max(0, backup_cursor - target_count)}')
        date_position = _choose_balanced_date_position(selected_positions, dates, date_counts, year_counts, month_counts, rng)
        selected_date = pd.Timestamp(dates[date_position]).normalize()
        selected_r7d = float(r7d_matrix[selected_index, date_position])
        row = queue.iloc[selected_index].copy()
        row[TIME_COL] = selected_date
        row['R7d'] = selected_r7d
        row['replacement_used'] = bool(selected_index >= target_count)
        row['source_initial_rank'] = int(slot + 1)
        row['selected_queue_index'] = int(selected_index)
        row['valid_date_candidate_count'] = int(len(selected_positions))
        row['selected_date_use_before'] = int(date_counts[selected_date])
        row['selected_year_use_before'] = int(year_counts[selected_date.year])
        row['selected_month_use_before'] = int(month_counts[selected_date.month])
        selected_rows.append(row)
        audit_rows.append({'type2_internal_stratum': stratum, 'type2_arm': row['type2_arm'], 'source_initial_rank': int(slot + 1), 'initial_grid_id': queue.iloc[slot][UNIQUE_ID_COL], 'selected_grid_id': row[UNIQUE_ID_COL], 'selected_queue_index': int(selected_index), 'replacement_used': bool(selected_index >= target_count), 'selected_date': selected_date, 'selected_R7d': selected_r7d, 'valid_date_candidate_count': int(len(selected_positions)), 'selected_date_use_before': int(date_counts[selected_date]), 'selected_year_use_before': int(year_counts[selected_date.year]), 'selected_month_use_before': int(month_counts[selected_date.month])})
        date_counts[selected_date] += 1
        year_counts[selected_date.year] += 1
        month_counts[selected_date.month] += 1
    selected = pd.DataFrame(selected_rows).reset_index(drop=True)
    audit = pd.DataFrame(audit_rows)
    return (selected, audit)

def match_dates_with_same_cell_replacements(queues: Mapping[str, pd.DataFrame], quotas: Mapping[str, int], rainfall: RainfallHistorySampler, valid_dates: Sequence[pd.Timestamp], rain_thresholds: Mapping[str, float], seed: int, output_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print_header('[4/7] 冻结网格后按C1双臂匹配降雨日期')
    all_queues = []
    queue_slices: Dict[str, Tuple[int, int]] = {}
    start = 0
    for stratum in C1_ACTIVE_STRATA:
        queue = queues[stratum].copy().reset_index(drop=True)
        end = start + len(queue)
        queue_slices[stratum] = (start, end)
        all_queues.append(queue)
        start = end
    all_candidates = pd.concat(all_queues, ignore_index=True, sort=False)
    print(f'待提取降雨网格总数（初选+候补）：{len(all_candidates)}')
    print(f'完整Train历史R7d结束日期数：{len(valid_dates)}')
    r7d_matrix = rainfall.sample_r7d_history(all_candidates, valid_dates)
    selected_parts = []
    audit_parts = []
    for stratum in C1_ACTIVE_STRATA:
        (start, end) = queue_slices[stratum]
        (selected, audit) = _select_stratum_with_replacements(queue=all_candidates.iloc[start:end].reset_index(drop=True), target_count=int(quotas[stratum]), dates=valid_dates, r7d_matrix=r7d_matrix[start:end], stratum=stratum, q25=float(rain_thresholds['q25']), positive_max=float(rain_thresholds['max']), min_r7d=Defaults.MIN_R7D, seed=int(seed))
        selected_parts.append(selected)
        audit_parts.append(audit)
        replacement_count = int(selected['replacement_used'].astype(bool).sum())
        print(f'   {stratum}: selected={len(selected)}, replacement={replacement_count}')
    del r7d_matrix
    gc.collect()
    selected_all = pd.concat(selected_parts, ignore_index=True, sort=False)
    match_audit = pd.concat(audit_parts, ignore_index=True, sort=False)
    if selected_all[UNIQUE_ID_COL].duplicated().any():
        raise RuntimeError('C1最终Type2日期匹配后出现重复网格。')
    observed = selected_all['type2_internal_stratum'].value_counts().to_dict()
    expected = {stratum: int(quotas[stratum]) for stratum in C1_ACTIVE_STRATA}
    if observed != expected:
        raise RuntimeError(f'C1内部层数量不一致：observed={observed}, expected={expected}')
    arm_counts = selected_all['type2_arm'].value_counts().to_dict()
    n = int(sum(expected.values()) // 2)
    expected_arms = {'A_TRIGGER_COUNTERFACTUAL': n, 'B_BACKGROUND_COUNTERFACTUAL': n}
    if arm_counts != expected_arms:
        raise RuntimeError(f'C1双臂数量不一致：observed={arm_counts}, expected={expected_arms}')
    selected_all = rainfall.attach_selected_daily_rain(selected_all)
    selected_all.to_csv(output_dir / 'Type2_C1双臂_最终固定网格与定向降雨日期.csv', index=False, encoding='utf-8-sig')
    match_audit.to_csv(output_dir / 'Type2_C1双臂_降雨日期匹配与同层替换审计.csv', index=False, encoding='utf-8-sig')
    return (selected_all, match_audit)

def build_type2_summary(selected: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    work = selected.copy()
    r7d = pd.to_numeric(work['R7d'], errors='coerce')
    q25 = float(r7d.loc[work['type2_arm'].eq('A_TRIGGER_COUNTERFACTUAL')].min()) if work['type2_arm'].eq('A_TRIGGER_COUNTERFACTUAL').any() else np.nan
    work['a_rain_audit_band'] = 'not_A_arm'
    a_mask = work['type2_arm'].eq('A_TRIGGER_COUNTERFACTUAL')
    work.loc[a_mask, 'a_rain_audit_band'] = 'A_R7D_GE_Q25'
    arm_summary = work.groupby(['type2_arm', 'background_risk_level'], dropna=False).agg(count=(UNIQUE_ID_COL, 'size'), replacement_count=('replacement_used', 'sum'), replacement_ratio=('replacement_used', 'mean'), r7d_min=('R7d', 'min'), r7d_mean=('R7d', 'mean'), r7d_max=('R7d', 'max'), unique_date_count=(TIME_COL, 'nunique'), unique_year_count=(TIME_COL, lambda series: pd.to_datetime(series).dt.year.nunique()), unique_month_count=(TIME_COL, lambda series: pd.to_datetime(series).dt.month.nunique()), spatial_block_count=('spatial_block', 'nunique'), mechanism_count=('grid_selection_mechanism', 'nunique')).reset_index()
    mechanism_summary = work.groupby(['type2_arm', 'type2_internal_stratum', 'grid_selection_mechanism_role', 'grid_selection_mechanism'], dropna=False).size().rename('count').reset_index()
    date_summary = work.assign(selected_year=pd.to_datetime(work[TIME_COL]).dt.year, selected_month=pd.to_datetime(work[TIME_COL]).dt.month).groupby(['type2_arm', 'type2_internal_stratum', 'selected_year', 'selected_month'], dropna=False).size().rename('count').reset_index()
    return (arm_summary, mechanism_summary, date_summary)

def parse_args(argv: Optional[Sequence[str]]=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='最终联合G3：正式H10-L45M45 Type1 + C1 Full Type2 的Train-only构建')
    parser.add_argument('--type1-train-file', type=Path, default=None)
    parser.add_argument('--type1-result-dir', type=Path, default=None)
    parser.add_argument('--public-eval-dir', type=Path, default=Defaults.PUBLIC_EVAL_DIR)
    parser.add_argument('--master-positive', type=Path, default=Defaults.MASTER_POSITIVE)
    parser.add_argument('--grid-shp', type=Path, default=Defaults.GRID_SHP)
    parser.add_argument('--static-xlsx', type=Path, default=Defaults.STATIC_XLSX)
    parser.add_argument('--rain-tif-dir', type=Path, default=Defaults.RAIN_TIF_DIR)
    parser.add_argument('--rain-thresholds-csv', type=Path, default=None)
    parser.add_argument('--kg-edge', type=Path, default=Defaults.KG_EDGE)
    parser.add_argument('--kg-attr-stats', type=Path, default=Defaults.KG_ATTR_STATS)
    parser.add_argument('--kg-grid-map', type=Path, default=Defaults.KG_GRID_MAP)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--buffer-m', type=float, default=Defaults.BUFFER_M)
    parser.add_argument('--project-crs', default=Defaults.PROJECT_CRS)
    parser.add_argument('--centroid-crs', default=Defaults.CENTROID_CRS)
    parser.add_argument('--spatial-block-m', type=float, default=Defaults.SPATIAL_BLOCK_M, help='仅用于空间分布审计，不参与Type2资格或排序')
    parser.add_argument('--background-low-q', type=float, default=Defaults.BACKGROUND_LOW_Q)
    parser.add_argument('--background-high-q', type=float, default=Defaults.BACKGROUND_HIGH_Q)
    parser.add_argument('--a-min-broken-groups', type=int, default=Defaults.A_MIN_BROKEN_GROUPS)
    parser.add_argument('--b-active-risk-q', type=float, default=Defaults.B_ACTIVE_RISK_Q)
    parser.add_argument('--backup-ratio', type=float, default=Defaults.BACKUP_RATIO)
    parser.add_argument('--min-backup-per-cell', type=int, default=Defaults.MIN_BACKUP_PER_CELL)
    parser.add_argument('--a-overflow-backup-ratio', type=float, default=Defaults.A_OVERFLOW_BACKUP_RATIO, help='Type 2-A 额外候补比例。')
    parser.add_argument('--global-risk-low-q', type=float, default=0.4, help='仅供旧支持模块拟合诊断，不用于最终筛选')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--save-xlsx', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--variant', default=FINAL_VARIANT, help='内部兼容参数，正式运行不修改')
    parser.add_argument('--screening-variant', choices=['KG_FULL', 'KG_NO_NEIGHBOR', 'KG_NO_PAIR',
                        'KG_ATTR_ONLY', 'KG_NO_FACTOR_CLASS', 'SUSCEPTIBILITY'], default='KG_FULL')
    return parser.parse_args(argv)

def main(argv: Optional[Sequence[str]]=None) -> None:
    args = parse_args(argv)
    if args.seed is None:
        args.seed = 51 if args.screening_variant == 'SUSCEPTIBILITY' else Defaults.RANDOM_SEED
    if args.variant != FINAL_VARIANT:
        raise ValueError(f'本脚本只允许固定变体：{FINAL_VARIANT}')
    if not 0.0 < args.background_low_q < args.background_high_q < 1.0:
        raise ValueError('背景风险分位必须满足0<low<high<1。')
    if int(args.a_min_broken_groups) < 2:
        raise ValueError('--a-min-broken-groups不能小于2。')
    if not 0.0 < float(args.b_active_risk_q) < 1.0:
        raise ValueError('--b-active-risk-q必须位于(0,1)。')
    if args.backup_ratio < 0:
        raise ValueError('--backup-ratio不能为负数。')
    if args.a_overflow_backup_ratio < 0:
        raise ValueError('--a-overflow-backup-ratio不能为负数。')
    output_dir = Path(args.output_dir) if args.output_dir is not None else Defaults.OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_support(args, output_dir)
    print(f'[OUTPUT] {output_dir}')
    type1_source = resolve_type1_source(args.type1_train_file, args.type1_result_dir)
    required_paths = [type1_source, args.master_positive, args.grid_shp, args.static_xlsx, args.rain_tif_dir] + [Path(args.public_eval_dir) / name for name in STRUCTURED_PUBLIC_FILES]
    if args.screening_variant != 'SUSCEPTIBILITY':
        required_paths.extend([args.kg_edge, args.kg_attr_stats, args.kg_grid_map])
    missing = [str(path) for path in required_paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError('缺失固定输入：\n' + '\n'.join(missing))
    if args.check_only:
        print('✅ 所有固定输入路径检查通过。')
        print(f'基准实验Train：{type1_source}')
        return
    print_header('[1/7] 读取正式H10-L45M45 Positive与Type1')
    source_train = read_table(type1_source, required=[UNIQUE_ID_COL, TIME_COL, LABEL_COL, NEG_TYPE_COL])
    (positive, fixed_type1, type1_audit) = extract_fixed_positive_type1(source_train)
    try:
        source_under_baseline = Path(type1_source).resolve().is_relative_to(BASELINE_EXPERIMENT_DIR.resolve())
    except (OSError, ValueError):
        source_under_baseline = False
    type1_audit['source_under_default_baseline_directory_legacy_check'] = bool(source_under_baseline)
    type1_audit['baseline_result_dir'] = str(BASELINE_RESULT_DIR)
    (grid, grid_projected, grid_lookup) = load_grid(args)
    coords = grid[[UNIQUE_ID_COL, LON_COL, LAT_COL]].drop_duplicates(UNIQUE_ID_COL)
    for frame in (positive, fixed_type1):
        frame.drop(columns=[LON_COL, LAT_COL], errors='ignore', inplace=True)
    positive = positive.merge(coords, on=UNIQUE_ID_COL, how='left', validate='many_to_one')
    fixed_type1 = fixed_type1.merge(coords, on=UNIQUE_ID_COL, how='left', validate='many_to_one')
    rainfall = RainfallHistorySampler(args.rain_tif_dir)
    positive = base.ensure_existing_sample_rain(positive, rainfall)
    fixed_type1 = base.ensure_existing_sample_rain(fixed_type1, rainfall)
    rain_thresholds = (load_rain_thresholds(args.rain_thresholds_csv, positive)
                       if args.rain_thresholds_csv is not None else positive_r7d_thresholds(positive))
    type1_audit.update({'source_path': str(type1_source), 'source_sha256': sha256_file(type1_source)})
    with (output_dir / '本次H10_L45M45_Type1输入审计.json').open('w', encoding='utf-8') as handle:
        json.dump(type1_audit, handle, ensure_ascii=False, indent=2, default=str)
    pd.DataFrame([rain_thresholds]).to_csv(output_dir / 'Train正样本R7d定向匹配冻结阈值.csv', index=False, encoding='utf-8-sig')
    print(f'Positive:Type1={len(positive)}:{len(fixed_type1)}')
    print(f'Positive R7d阈值：{rain_thresholds}')
    public_ids = structured_public_grid_ids(args.public_eval_dir)
    master_positive = base.load_master_positive(args.master_positive, grid)
    from screening_variants import install_variant
    install_variant(sys.modules[__name__], args.screening_variant)
    (candidates, type2_model, background_threshold_df, mechanism_threshold_df, buffer_audit) = build_kg_background_candidates(args, positive, master_positive, public_ids, grid_projected, grid_lookup, output_dir)
    quotas = split_c1_dual_arm_quotas(len(positive))
    if args.screening_variant == 'SUSCEPTIBILITY':
        from screening_variants import build_susceptibility_queues
        (queues, initial_grids, backup_grids) = build_susceptibility_queues(sys.modules[__name__], candidates, len(positive), int(args.seed), output_dir)
    else:
        (queues, initial_grids, backup_grids) = build_grid_queues(candidates, positive_count=len(positive), backup_ratio=float(args.backup_ratio), min_backup_per_cell=int(args.min_backup_per_cell), a_overflow_backup_ratio=float(args.a_overflow_backup_ratio), seed=int(args.seed), output_dir=output_dir)
    del type2_model, master_positive, grid_projected, grid_lookup, candidates
    gc.collect()
    train_end = pd.to_datetime(positive[TIME_COL], errors='coerce').max().normalize()
    valid_dates = rainfall.valid_end_dates(pd.Timestamp('1998-01-01'), train_end, Defaults.FLOOD_MONTHS, Defaults.EXCLUDED_PROCESS_START, Defaults.EXCLUDED_PROCESS_END)
    (selected_type2, date_match_audit) = match_dates_with_same_cell_replacements(queues, quotas, rainfall, valid_dates, rain_thresholds, seed=int(args.seed), output_dir=output_dir)
    print_header('[5/7] 检查C1双臂降雨区间、背景层和数量')
    r7d = pd.to_numeric(selected_type2['R7d'], errors='coerce')
    arm_a = selected_type2['type2_arm'].eq('A_TRIGGER_COUNTERFACTUAL')
    arm_b = selected_type2['type2_arm'].eq('B_BACKGROUND_COUNTERFACTUAL')
    a_rain_ok = r7d.ge(rain_thresholds['q25']) & r7d.le(rain_thresholds['max'])
    b_rain_ok = r7d.gt(Defaults.MIN_R7D) & r7d.lt(rain_thresholds['q25'])
    if not a_rain_ok.loc[arm_a].all():
        raise RuntimeError('C1 A臂存在不符合Q25<=R7d<=正样本最大值的样本。')
    if not b_rain_ok.loc[arm_b].all():
        raise RuntimeError('C1 B臂存在不符合0.1<R7d<Q25的样本。')
    if not selected_type2.loc[arm_a, 'background_risk_level'].eq('L').all():
        raise RuntimeError('C1 A臂存在非低背景风险网格。')
    if not selected_type2.loc[selected_type2['type2_internal_stratum'].eq(C1_STRATUM_B_M), 'background_risk_level'].eq('M').all():
        raise RuntimeError('C1 B-M内部层背景风险不正确。')
    if not selected_type2.loc[selected_type2['type2_internal_stratum'].eq(C1_STRATUM_B_H), 'background_risk_level'].eq('H').all():
        raise RuntimeError('C1 B-H内部层背景风险不正确。')
    if not selected_type2.loc[arm_a, 'c1_a_role_eligible'].fillna(False).astype(bool).all():
        raise RuntimeError('C1 A臂存在未通过KG机制断裂资格的最终样本。')
    if not selected_type2.loc[arm_b, 'c1_b_role_eligible'].fillna(False).astype(bool).all():
        raise RuntimeError('C1 B臂存在未通过KG核心+放大风险活跃资格的最终样本。')
    if not selected_type2['counterfactual_explanation'].fillna('').astype(str).str.strip().ne('').all():
        raise RuntimeError('C1最终Type2存在空KG反事实解释。')
    expected_arm_count = len(positive)
    arm_counts = selected_type2['type2_arm'].value_counts().to_dict()
    expected_arms = {'A_TRIGGER_COUNTERFACTUAL': expected_arm_count, 'B_BACKGROUND_COUNTERFACTUAL': expected_arm_count}
    if arm_counts != expected_arms:
        raise RuntimeError(f'C1双臂数量错误：observed={arm_counts}, expected={expected_arms}')
    a_band = pd.Series('', index=selected_type2.index, dtype=object)
    a_band.loc[arm_a & r7d.lt(rain_thresholds['q50'])] = 'Q25_Q50'
    a_band.loc[arm_a & r7d.ge(rain_thresholds['q50']) & r7d.lt(rain_thresholds['q75'])] = 'Q50_Q75'
    a_band.loc[arm_a & r7d.ge(rain_thresholds['q75'])] = 'Q75_MAX'
    selected_type2['a_rain_audit_band'] = a_band
    a_band_audit = selected_type2.loc[arm_a].groupby('a_rain_audit_band', dropna=False).agg(count=(UNIQUE_ID_COL, 'size'), r7d_min=('R7d', 'min'), r7d_mean=('R7d', 'mean'), r7d_max=('R7d', 'max')).reset_index()
    a_band_audit.to_csv(output_dir / 'Type2_C1_A臂R7d区间覆盖审计.csv', index=False, encoding='utf-8-sig')
    (cell_summary, mechanism_summary, date_summary) = build_type2_summary(selected_type2)
    cell_summary.to_csv(output_dir / 'Type2_C1双臂最终统计.csv', index=False, encoding='utf-8-sig')
    mechanism_summary.to_csv(output_dir / 'Type2_C1双臂KG机制覆盖统计.csv', index=False, encoding='utf-8-sig')
    date_summary.to_csv(output_dir / 'Type2_C1双臂年份月份分布.csv', index=False, encoding='utf-8-sig')
    explanation_cols = [column for column in [UNIQUE_ID_COL, TIME_COL, 'type2_arm', 'type2_internal_stratum', 'background_risk_level', 'R7d', 'risk_closure_norm', 'counter_evidence_norm', 'neighbor_exposure_norm', 'c1_broken_groups', 'c1_core_broken_groups', 'c1_amplifying_broken_groups', 'c1_broken_group_labels', 'c1_core_broken_group_labels', 'c1_amplifying_broken_group_labels', 'c1_active_risk_groups', 'c1_core_active_risk_groups', 'c1_amplifying_active_risk_groups', 'c1_active_risk_group_labels', 'c1_core_active_risk_group_labels', 'c1_amplifying_active_risk_group_labels', 'c1_key_counter_group', 'c1_key_counter_group_label', 'c1_key_risk_group', 'c1_key_risk_group_label', 'top_risk_paths', 'top_counter_paths', 'c1_role_rule', 'counterfactual_explanation'] if column in selected_type2.columns]
    selected_type2[explanation_cols].to_csv(output_dir / 'Type2_C1样本级KG机制解释.csv', index=False, encoding='utf-8-sig')
    print(cell_summary.to_string(index=False))
    print_header('[6/7] 写出最终1:1:2 Train和固定结构化公共评价集')
    static = read_static_low_memory(args.static_xlsx)
    new_type2 = base.build_type2_rows(selected_type2, static, FINAL_VARIANT)
    new_type2['type2_variant'] = FINAL_VARIANT
    new_type2['method_name'] = FINAL_METHOD_NAME
    if args.screening_variant != 'KG_FULL':
        new_type2['type2_variant'] = args.screening_variant
        new_type2['method_name'] = args.screening_variant
    if args.screening_variant == 'SUSCEPTIBILITY':
        new_type2[NEG_TYPE_COL] = 'Type2_Tabular_WoE_NonKG'
        new_type2['method_name'] = 'G3-Tab'
    final_train = base.assemble_train_dataset(positive, fixed_type1, new_type2)
    final_train['final_method_variant'] = 'FINAL_G3_TYPE1_L45M45_H10_TYPE2_C1_FULL'
    final_train['final_method_name'] = FINAL_METHOD_NAME
    if args.screening_variant != 'KG_FULL':
        final_train['final_method_variant'] = args.screening_variant
        final_train['final_method_name'] = args.screening_variant
    train_csv = output_dir / '训练集_正负样本_带静态特征_带降雨.csv'
    final_train.to_csv(train_csv, index=False, encoding='utf-8-sig')
    final_train.to_csv(output_dir / '训练集_正负样本_带静态特征.csv', index=False, encoding='utf-8-sig')
    if args.save_xlsx:
        final_train.to_excel(output_dir / '训练集_正负样本_带静态特征_带降雨.xlsx', index=False, engine='openpyxl')
        final_train.to_excel(output_dir / '训练集_正负样本_带静态特征.xlsx', index=False, engine='openpyxl')
    public_audit = copy_structured_public_files(args.public_eval_dir, output_dir)
    public_audit.to_csv(output_dir / '固定结构化公共评价集_SHA256审计.csv', index=False, encoding='utf-8-sig')
    composition = pd.DataFrame([{'sample_role': 'Positive', 'count': len(positive), 'source': 'current_run_type1_stage_positive'}, {'sample_role': 'Type1', 'count': len(fixed_type1), 'source': 'formal_H10_L45M45_stage'}, {'sample_role': 'Type2', 'count': len(new_type2), 'source': FINAL_VARIANT}])
    composition.to_csv(output_dir / 'Train样本构成审计.csv', index=False, encoding='utf-8-sig')
    print_header('[7/7] 保存方法信息与固定输入审计')
    source_rows = [{'input': 'formal_H10_L45M45_train_for_positive_type1', 'path': str(type1_source), 'sha256': sha256_file(type1_source)}, {'input': 'master_positive', 'path': str(args.master_positive), 'sha256': sha256_file(args.master_positive)}, {'input': 'static_features', 'path': str(args.static_xlsx), 'sha256': sha256_file(args.static_xlsx)}]
    if args.screening_variant != 'SUSCEPTIBILITY':
        source_rows.extend({'input': name, 'path': str(path), 'sha256': sha256_file(path)}
                           for name, path in [('kg_edge', args.kg_edge), ('kg_attribute_stats', args.kg_attr_stats), ('kg_grid_mapping', args.kg_grid_map)])
    if args.rain_thresholds_csv is not None:
        source_rows.append({'input': 'frozen_rain_thresholds', 'path': str(args.rain_thresholds_csv),
                            'sha256': sha256_file(args.rain_thresholds_csv)})
    pd.DataFrame(source_rows).to_csv(output_dir / '固定输入_SHA256审计.csv', index=False, encoding='utf-8-sig')
    payload = {'patch_version': PATCH_VERSION, 'variant': 'FINAL_G3_TYPE1_L45M45_H10_TYPE2_C1_FULL', 'type2_component_variant': FINAL_VARIANT, 'method_name': FINAL_METHOD_NAME, 'positive_count': int(len(positive)), 'fixed_type1_count': int(len(fixed_type1)), 'type2_count': int(len(new_type2)), 'ratio': '1:1:2', 'type1_source': str(type1_source), 'type1_rule': 'provided_type1_source', 'type2_order': 'kg_mechanism_role_eligibility_then_freeze_grid_then_match_rainfall_date', 'type2_internal_strata': quotas, 'type2_arms': {'A_TRIGGER_COUNTERFACTUAL': int(len(positive)), 'B_BACKGROUND_COUNTERFACTUAL': int(len(positive))}, 'background_risk_thresholds': background_threshold_df.iloc[0].to_dict(), 'positive_r7d_thresholds': rain_thresholds, 'kg_metrics_used_for_selection': ['risk_closure_norm', 'counter_evidence_norm', 'neighbor_exposure_norm', 'five_group_risk_counter_states'], 'kg_mechanism_groups': list(MECHANISM_GROUPS), 'grid_selection': 'fixed_seed_random_within_kg_mechanism_role_eligible_pool', 'mechanism_role_used_for_selection': True, 'a_role_rule': 'L+core_break+amplifying_break+neighbor_gate', 'b_role_rule': 'M_or_H+core_risk_active+amplifying_risk_active', 'a_min_broken_groups': int(args.a_min_broken_groups), 'b_active_risk_q': float(args.b_active_risk_q), 'mechanism_role_thresholds': mechanism_threshold_df.iloc[0].to_dict(), 'spatial_block_audit_size_m': float(args.spatial_block_m), 'a_overflow_backup_ratio': float(args.a_overflow_backup_ratio), 'a_overflow_rule': 'append_fixed_seed_random_overflow_after_nominal_backup_without_rainfall_prefilter', 'date_balance': 'within_internal_stratum_minimize_same_date_then_same_year_then_same_month', 'replacement_rule': 'same_internal_mechanism_role_stratum_only', 'public_eval_protocol': 'structured_fixed', 'test_used_for_selection': False, 'regional_process_used_for_selection': False, 'seed': int(args.seed)}
    if args.screening_variant != 'KG_FULL':
        payload = {'screening_variant': args.screening_variant, 'seed': int(args.seed),
                   'positive_count': len(positive), 'type1_count': len(fixed_type1),
                   'type2_count': len(new_type2), 'background_thresholds': background_threshold_df.iloc[0].to_dict(),
                   'positive_r7d_thresholds': rain_thresholds}
    for name in ('C1_KG机制锚定双臂_阈值与运行信息.json', 'Type2_C1_KG机制双臂_方法阈值与运行信息.json'):
        with (output_dir / name).open('w', encoding='utf-8') as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
    print('\n✅ C1 KG机制锚定双臂Train构建完成')
    print(f'输出目录：{output_dir}')
    print(f'Positive:Type1:Type2 = {len(positive)}:{len(fixed_type1)}:{len(new_type2)}')
    print(f"Type2双臂：{selected_type2['type2_arm'].value_counts().to_dict()}")
    print(f"内部层：{selected_type2['type2_internal_stratum'].value_counts().to_dict()}")
    print(f"同内部层替换数：{int(selected_type2['replacement_used'].astype(bool).sum())}")
    if 'backup_capacity_stage' in selected_type2.columns:
        overflow_selected = int(selected_type2['backup_capacity_stage'].eq('overflow_reserve').sum())
        print(f'A臂溢出候补实际使用数：{overflow_selected}')
    print(f'Train文件：{train_csv}')
    print('固定结构化公共Val/Test已按SHA256复制或核验。')
if __name__ == '__main__':
    main()
