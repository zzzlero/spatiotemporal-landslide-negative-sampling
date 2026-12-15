from __future__ import annotations
import os
from pathlib import Path

import geopandas as gpd
import argparse
from collections import deque
import pandas as pd
import numpy as np
import os
import hashlib
from pathlib import Path
import random
import pickle
import json
import time
import warnings
from datetime import timedelta, datetime
import re
import rasterio
from rasterio.transform import rowcol
from pyproj import Transformer, CRS
warnings.filterwarnings('ignore')

class Config:
    PROJECT_ROOT = Path(os.environ.get('LANDSLIDE_PROJECT_ROOT', str(Path(__file__).resolve().parent / 'project')))
    PAPER1_ROOT = PROJECT_ROOT
    TYPE1_ROOT = PROJECT_ROOT / '02-仅第一类消融-分层'
    STAGE_A_DIR = TYPE1_ROOT / '02-第一类负样本-阶段A_H层必要性'
    COMMON_DATA_DIR = PROJECT_ROOT / '数据集汇总' / '数据集'
    EXPERIMENT_DIR = STAGE_A_DIR
    BASE_SPLIT_DIR = str(COMMON_DATA_DIR)
    TRAIN_POS_CSV = str(COMMON_DATA_DIR / 'train.csv')
    VAL_POS_CSV = ''
    TEST_POS_CSV = ''
    MASTER_POSITIVE_CSV = os.environ.get('LANDSLIDE_INVENTORY', str(Path(__file__).resolve().parent / 'inputs/inventory.csv'))
    SANMING_GRID_SHP = os.environ.get('LANDSLIDE_GRID', str(Path(__file__).resolve().parent / 'inputs/grid.shp'))
    STATIC_FEATURES_XLSX = os.environ.get('LANDSLIDE_STATIC', str(Path(__file__).resolve().parent / 'inputs/static.xlsx'))
    RAIN_TIF_DIR = os.environ.get('LANDSLIDE_RAIN_DIR', str(Path(__file__).resolve().parent / 'inputs/rain'))
    BASELINE_OUTPUT_DIR = str(PAPER1_ROOT / '01-基准实验正负样本-正样本加随机时间+缓冲区外随机采样' / '实验结果')
    BASELINE_TRAIN_FINAL_CSV = os.path.join(BASELINE_OUTPUT_DIR, '训练集_正负样本_带静态特征.csv')
    BASELINE_VAL_FINAL_CSV = ''
    BASELINE_TEST_FINAL_CSV = ''
    OUTPUT_DIR = str(EXPERIMENT_DIR / '实验结果' / 'AUTO_Q40_75_90_SW30' / '实验结果')
    TRAIN_CSV = os.path.join(OUTPUT_DIR, '训练集_正负样本_带静态特征.csv')
    VAL_CSV = os.path.join(OUTPUT_DIR, '验证集_正负样本_带静态特征.csv')
    TEST_CSV = os.path.join(OUTPUT_DIR, '测试集_正负样本_带静态特征.csv')
    ALL_CSV = os.path.join(OUTPUT_DIR, '正负样本_带静态特征.csv')
    ALL_XLSX = os.path.join(OUTPUT_DIR, '正负样本_带静态特征.xlsx')
    TRAIN_WITH_RAIN_CSV = os.path.join(OUTPUT_DIR, '训练集_正负样本_带静态特征_带降雨.csv')
    TRAIN_WITH_RAIN_XLSX = os.path.join(OUTPUT_DIR, '训练集_正负样本_带静态特征_带降雨.xlsx')
    VAL_WITH_RAIN_CSV = os.path.join(OUTPUT_DIR, '验证集_正负样本_带静态特征_带降雨.csv')
    VAL_WITH_RAIN_XLSX = os.path.join(OUTPUT_DIR, '验证集_正负样本_带静态特征_带降雨.xlsx')
    TEST_WITH_RAIN_CSV = os.path.join(OUTPUT_DIR, '测试集_正负样本_带静态特征_带降雨.csv')
    TEST_WITH_RAIN_XLSX = os.path.join(OUTPUT_DIR, '测试集_正负样本_带静态特征_带降雨.xlsx')
    ALL_WITH_RAIN_CSV = os.path.join(OUTPUT_DIR, '正负样本_带静态特征_带降雨.csv')
    ALL_WITH_RAIN_XLSX = os.path.join(OUTPUT_DIR, '正负样本_带静态特征_带降雨.xlsx')
    TRAIN_RULE_SUMMARY_CSV = os.path.join(OUTPUT_DIR, '训练集_Type1规则汇总.csv')
    GRID_RAIN_THRESHOLD_CSV = os.path.join(OUTPUT_DIR, '训练集_网格正样本事件数统计.csv')
    TRAIN_RPS_THRESHOLD_CSV = os.path.join(OUTPUT_DIR, '训练集_RPS降雨分层冻结阈值.csv')
    TYPE1_DETAIL_CSV = os.path.join(OUTPUT_DIR, 'Type1选择明细.csv')
    TYPE1_SOURCE_SUMMARY_CSV = os.path.join(OUTPUT_DIR, 'Type1来源统计汇总.csv')
    TYPE1_LAYER_SUMMARY_CSV = os.path.join(OUTPUT_DIR, 'Type1_RPS分层统计汇总.csv')
    TYPE1_RAIN_SCAN_SUMMARY_CSV = os.path.join(OUTPUT_DIR, '降雨栅格扫描汇总.csv')
    FIXED_TYPE2_SUMMARY_CSV = os.path.join(OUTPUT_DIR, '固定Type2来源统计.csv')
    FIXED_TYPE2_BOUNDARY_AUDIT_CSV = os.path.join(OUTPUT_DIR, '固定Type2_统一边界过滤审计.csv')
    FIXED_TYPE2_SOURCE_SHA256_CSV = os.path.join(OUTPUT_DIR, '固定Type2_基准来源文件SHA256.csv')
    FIXED_TYPE2_KEY_SHA256_CSV = os.path.join(OUTPUT_DIR, '固定Type2_KeySHA256审计.csv')
    BUFFER_DISTANCE = 1000
    FLOOD_SEASON_MONTHS = [4, 5, 6, 7, 8, 9]
    START_YEAR = 1998
    END_YEAR = 2024
    RANDOM_SEED = 42
    RATIO_SAME_GRID = 1
    RATIO_BUFFER_OUT = 2
    REQUIRE_FIXED_TYPE2_BOUNDARY_AUDIT = True
    MIN_FIXED_TYPE2_BOUNDARY_AREA_RATIO = 0.5
    CHECKPOINT_SIGNATURE_VERSION = 'final_g3_type1_l45m45_h10_strict_quota_v1_20260820'
    RAIN_FEATURE_DAYS = [0, 1, 2, 3, 4, 5, 6]
    RAIN_WINDOW_NAME = 'R7d_current_day_plus_prev6'
    SAFE_DAY_WINDOW = 30
    RPS_LOW_Q = 0.4
    RPS_MID_Q = 0.75
    RPS_HIGH_Q = 0.9
    RPS_RATIO_LOW = 0.45
    RPS_RATIO_MID = 0.45
    RPS_RATIO_HIGH = 0.1
    POS_SAMPLE_WEIGHT = 1.0
    TYPE2_SAMPLE_WEIGHT = 1.0
    TYPE1_WEIGHT_L = 1.0
    TYPE1_WEIGHT_M = 1.0
    TYPE1_WEIGHT_H = 1.0
    ENABLE_RESUME = True
    ENABLE_RAIN_VALUE_DISK_CACHE = True
    RAIN_VALUE_CACHE_PKL = os.path.join(OUTPUT_DIR, '_cache_rain_value_by_grid_date.pkl')
    CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, '_checkpoints')
    RAIN_CACHE_FLUSH_EVERY = 20000
    RAIN_OUTPUT_COLS = ['当日降雨'] + [f'前{i}日降雨' for i in range(1, 7)]
    RPS_USE_FLOOD_SEASON_ONLY = True
    RPS_EXCLUDE_ABOVE_HIGH_Q = True
    RPS_ALLOW_LAYER_FALLBACK = False
    MAX_CANDIDATES_PER_SAMPLE_LAYER = 256
    EXCLUDED_PROCESS_START = '2022-05-27'
    EXCLUDED_PROCESS_END = '2022-06-20'
    FROZEN_THRESHOLD_PATH = ''
    STAGE_A_TAG = 'H10_L45M45'
    UNIQUE_ID_COL = 'unique_id'
    TIME_COL = '滑坡发生时间'
    LABEL_COL = '有无滑坡'
    LONGITUDE_COL = '经度'
    LATITUDE_COL = '纬度'
    SHP_ENCODING = 'gbk'
    TYPE1_NEG_TYPE = 'Type1_SameGrid_StageA_H10_L45M45'
    TYPE2_NEG_TYPE = 'Type2_BufferOut_RandomGrid'
    ABLATION_TYPE = 'StageA_H10_L45M45 + FixedBaselineTrainType2'
config = Config()
UNIQUE_ID_COL = config.UNIQUE_ID_COL
SLIDE_TIME_COL = config.TIME_COL
SLIDE_LABEL_COL = config.LABEL_COL
LONGITUDE_COL = config.LONGITUDE_COL
LATITUDE_COL = config.LATITUDE_COL
BUFFER_DISTANCE = config.BUFFER_DISTANCE
FLOOD_SEASON_MONTHS = config.FLOOD_SEASON_MONTHS
START_YEAR = config.START_YEAR
END_YEAR = config.END_YEAR
RANDOM_SEED = config.RANDOM_SEED
ABLATION_TYPE = config.ABLATION_TYPE
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
assert len(config.RAIN_FEATURE_DAYS) == 7, f'当前实验应使用R7d，即7个降雨时间步；实际为 {len(config.RAIN_FEATURE_DAYS)}'
assert config.RAIN_FEATURE_DAYS == [0, 1, 2, 3, 4, 5, 6], f'当前实验应为当日+前6日：[0,1,2,3,4,5,6]，实际为 {config.RAIN_FEATURE_DAYS}'
tif_date_dict = {}
valid_rain_dates = []
rain_data_cache = {}
grid_centroid_dict = {}
rain_dataset_cache = {}
rain_transform_cache = {}
rain_array_cache = {}
rain_crs_cache = {}
transformer_cache = {}
rain_cache_dirty_count = 0
known_positive_times_by_grid = {}

def clean_id(id_str):
    if pd.isna(id_str):
        return ''
    text = str(id_str).replace('\ufeff', '').replace('ï»¿', '').strip()
    if text == '':
        return ''
    match = re.fullmatch('(?i)(?:grid[\\s_-]*)?(\\d+)[\\s_-]+(\\d+)', text)
    if match:
        return f'{match.group(1)}_{match.group(2)}'
    text = re.sub('(?i)^grid[\\s_-]*', '', text, count=1).strip()
    try:
        numeric = float(text)
        if np.isfinite(numeric) and abs(numeric - int(numeric)) < 1e-09 and re.fullmatch('-?\\d+(?:\\.0+)?', text):
            return str(int(numeric))
    except Exception:
        pass
    return text

def clean_time_str(time_str):
    if pd.isna(time_str):
        return pd.NaT
    try:
        if isinstance(time_str, pd.Timestamp):
            return time_str
        return pd.to_datetime(time_str)
    except Exception:
        return pd.NaT

def generate_sample_id(idx, unique_id, typ, neg_type=''):
    clean_uid = str(unique_id).replace('/', '_sl_').replace('\\', '_bs_')
    if pd.isna(neg_type):
        neg_type = ''
    else:
        neg_type = str(neg_type)
    short_neg = ''.join([c for c in neg_type if c.isalnum() or c in ['_', '-']])[:20] if neg_type else ''
    return f'{typ}_{short_neg}_{idx}_U{clean_uid}'

def generate_flood_season_date(year):
    month = random.choice(FLOOD_SEASON_MONTHS)
    day = random.randint(1, 28)
    return pd.Timestamp(year=year, month=month, day=day)

def get_feature_by_id(id_list, static_df, id_col, feature_cols):
    static_df = static_df.copy()
    static_df[id_col] = static_df[id_col].apply(clean_id)
    feature_dict = dict(zip(static_df[id_col], static_df[feature_cols].to_dict('records')))
    result = [feature_dict.get(clean_id(uid), {col: np.nan for col in feature_cols}) for uid in id_list]
    return pd.DataFrame(result)

def normalize_time_list(times):
    out = []
    for t in times:
        tt = clean_time_str(t)
        if pd.notna(tt):
            out.append(pd.Timestamp(tt).normalize())
    return out

def get_transformer(src_crs):
    if src_crs is None:
        return None
    key = str(src_crs)
    if key not in transformer_cache:
        transformer_cache[key] = Transformer.from_crs('EPSG:4326', src_crs, always_xy=True)
    return transformer_cache[key]

def expected_type1_count(n_pos):
    n_rounds = int(config.RATIO_SAME_GRID)
    extra_ratio = float(config.RATIO_SAME_GRID) - n_rounds
    expected = n_rounds * n_pos
    if extra_ratio > 1e-08:
        expected += int(round(n_pos * extra_ratio))
    return int(expected)

def filter_positive_split_table_if_needed(df, name='表格文件'):
    if 'split' not in df.columns:
        return df
    text = str(name).lower()
    if 'train' in text or '训练' in text:
        target_split = 'train'
    elif 'val' in text or 'valid' in text or '验证' in text:
        target_split = 'valid'
    elif 'test' in text or '测试' in text:
        target_split = 'test'
    else:
        return df
    out = df[df['split'].astype(str).str.lower() == target_split].copy()
    if '有无滑坡' not in out.columns and 'label' in out.columns:
        out['有无滑坡'] = out['label']
    if '负样本类别' not in out.columns and 'sample_type' in out.columns:
        out['负样本类别'] = out['sample_type']
    print(f'✅ 从事件划分总表筛选 {target_split}: {len(df)} -> {len(out)}')
    return out

def read_csv_robust(csv_path, name='CSV文件', required_cols=None):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'{name} 不存在：{csv_path}')
    encodings = ['utf-8-sig', 'utf-8', 'gb18030', 'gbk', 'cp936']
    last_error = None
    for enc in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=enc, encoding_errors='strict', low_memory=False)
            df.columns = [str(c).strip() for c in df.columns]
            if required_cols is not None:
                missing = [c for c in required_cols if c not in df.columns]
                if missing:
                    print(f'⚠️ {name} 使用编码 {enc} 读取成功，但缺少字段：{missing}；当前字段={list(df.columns)}')
                else:
                    print(f'✅ {name} 读取成功：encoding={enc}，行数={len(df)}，列数={len(df.columns)}')
            else:
                print(f'✅ {name} 读取成功：encoding={enc}，行数={len(df)}，列数={len(df.columns)}')
            return filter_positive_split_table_if_needed(df, name if 'name' in locals() else required_name if 'required_name' in locals() else '表格文件')
        except UnicodeDecodeError as e:
            last_error = e
            continue
        except Exception as e:
            last_error = e
            continue
    raise RuntimeError(f'{name} 尝试多种编码仍读取失败：{csv_path}\n已尝试编码：{encodings}\n最后错误：{repr(last_error)}\n建议：用 Excel/WPS 另存为 CSV UTF-8，或确认文件不是 xlsx 被误命名为 csv。')

def read_table_robust(path, name='表格文件', required_cols=None):
    if not os.path.exists(path):
        raise FileNotFoundError(f'{name} 不存在：{path}')
    suffix = os.path.splitext(str(path))[1].lower()
    if suffix in ['.xlsx', '.xls']:
        try:
            df = pd.read_excel(path, engine='openpyxl' if suffix == '.xlsx' else None)
            df.columns = [str(c).strip() for c in df.columns]
            if required_cols is not None:
                missing = [c for c in required_cols if c not in df.columns]
                if missing:
                    raise KeyError(f'{name} Excel读取成功，但缺少字段：{missing}；当前字段={list(df.columns)}')
            print(f'✅ {name} 读取成功：Excel，行数={len(df)}，列数={len(df.columns)}')
            return df
        except Exception as e:
            raise RuntimeError(f'{name} Excel读取失败：{path} | {e}')
    return read_csv_robust(path, name=name, required_cols=required_cols)

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for block in iter(lambda : file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def canonical_frame_sha256(df, columns, sort_columns=None):
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f'canonical SHA256缺少字段：{missing}')
    out = df.loc[:, columns].copy()
    for col in columns:
        if col == SLIDE_TIME_COL:
            parsed = pd.to_datetime(out[col], errors='coerce')
            if parsed.isna().any():
                raise ValueError('canonical SHA256中的日期存在无法解析值。')
            out[col] = parsed.dt.strftime('%Y-%m-%d')
        elif col in {LONGITUDE_COL, LATITUDE_COL}:
            out[col] = pd.to_numeric(out[col], errors='coerce').round(8).astype(str)
        else:
            out[col] = out[col].fillna('').astype(str).str.strip()
    order = list(sort_columns or columns)
    out = out.sort_values(order, kind='mergesort').reset_index(drop=True)
    payload = out.to_csv(index=False, lineterminator='\n').encode('utf-8')
    return hashlib.sha256(payload).hexdigest()

def fixed_type2_key_sha256(type2_df):
    return canonical_frame_sha256(type2_df, [UNIQUE_ID_COL, SLIDE_TIME_COL, '负样本类别'], [UNIQUE_ID_COL, SLIDE_TIME_COL, '负样本类别'])

def _ratio_percent(value):
    pct = int(round(float(value) * 100))
    if abs(float(value) - pct / 100.0) > 1e-09:
        raise ValueError(f'比例必须能精确表示为整数百分比：{value}')
    return pct

def validate_or_generate_experiment_tag(tag, low, mid, high):
    (l_pct, m_pct, h_pct) = map(_ratio_percent, (low, mid, high))
    text = str(tag or '').strip()
    if text == '' or text.upper() == 'AUTO':
        return f'H{h_pct:02d}_L{l_pct:02d}M{m_pct:02d}'
    patterns = ['H(?P<h>\\d{1,3})[_-]?L(?P<l>\\d{1,3})M(?P<m>\\d{1,3})', 'LM(?P<l>\\d{1,3})M(?P<m>\\d{1,3})(?:[_-]?H(?P<h>\\d{1,3}))?', 'L(?P<l>\\d{1,3})M(?P<m>\\d{1,3})(?:[_-]?H(?P<h>\\d{1,3}))?']
    parsed = None
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            parsed = match.groupdict()
            break
    if parsed is None:
        raise ValueError(f'实验tag必须包含可审计的L/M/H比例，或使用AUTO：tag={text}')
    tag_l = int(parsed['l'])
    tag_m = int(parsed['m'])
    tag_h = int(parsed.get('h') or 0)
    if (tag_l, tag_m, tag_h) != (l_pct, m_pct, h_pct):
        raise ValueError(f'实验tag与实际比例不一致：tag={text}解析为L/M/H={tag_l}/{tag_m}/{tag_h}，实际={l_pct}/{m_pct}/{h_pct}')
    return text

def _signature_frame_bytes(df, columns):
    out = pd.DataFrame(index=range(len(df)))
    for col in columns:
        if col in df.columns:
            series = df[col].reset_index(drop=True)
        else:
            series = pd.Series(['__MISSING_COLUMN__'] * len(df))
        if col == SLIDE_TIME_COL:
            parsed = pd.to_datetime(series, errors='coerce')
            normalized = parsed.dt.strftime('%Y-%m-%d')
            out[col] = normalized.where(parsed.notna(), series.astype(str))
        else:
            out[col] = series.astype(str).fillna('__NA__')
    return out.to_csv(index=False, lineterminator='\n').encode('utf-8')

def build_split_input_signature(pos_df, fixed_type2_df, dataset_name, rps_thresholds):
    digest = hashlib.sha256()
    config_payload = {'signature_version': config.CHECKPOINT_SIGNATURE_VERSION, 'dataset': str(dataset_name), 'random_seed': int(config.RANDOM_SEED), 'ratio_same_grid': float(config.RATIO_SAME_GRID), 'ratio_buffer_out': float(config.RATIO_BUFFER_OUT), 'rain_feature_days': list(config.RAIN_FEATURE_DAYS), 'safe_day_window': int(config.SAFE_DAY_WINDOW), 'rps_low_q': float(config.RPS_LOW_Q), 'rps_mid_q': float(config.RPS_MID_Q), 'rps_high_q': float(config.RPS_HIGH_Q), 'train_rps_q40': float(rps_thresholds['q40']), 'train_rps_q75': float(rps_thresholds['q75']), 'train_rps_q90': float(rps_thresholds['q90']), 'rps_ratio_low': float(config.RPS_RATIO_LOW), 'rps_ratio_mid': float(config.RPS_RATIO_MID), 'rps_ratio_high': float(config.RPS_RATIO_HIGH), 'min_fixed_type2_boundary_area_ratio': float(config.MIN_FIXED_TYPE2_BOUNDARY_AREA_RATIO)}
    digest.update(json.dumps(config_payload, ensure_ascii=False, sort_keys=True).encode('utf-8'))
    digest.update(_signature_frame_bytes(pos_df, [UNIQUE_ID_COL, SLIDE_TIME_COL, SLIDE_LABEL_COL]))
    digest.update(_signature_frame_bytes(fixed_type2_df, [UNIQUE_ID_COL, SLIDE_TIME_COL, '负样本类别', 'dataset', SLIDE_LABEL_COL, 'type2_boundary_area_ratio', 'type2_boundary_ratio_source', 'type2_boundary_keep', 'type2_boundary_filter_reason']))
    return digest.hexdigest()

def _normalize_bool_series(series):
    mapping = {'true': True, '1': True, 'yes': True, 'y': True, '是': True, 'false': False, '0': False, 'no': False, 'n': False, '否': False}

    def convert(value):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if pd.isna(value):
            return np.nan
        key = str(value).strip().lower()
        return mapping.get(key, np.nan)
    return series.apply(convert)

def validate_fixed_type2_boundary(type2_df, dataset_name, source_path):
    required = ['type2_boundary_area_ratio', 'type2_boundary_ratio_source', 'type2_boundary_keep']
    missing = [col for col in required if col not in type2_df.columns]
    if missing:
        if config.REQUIRE_FIXED_TYPE2_BOUNDARY_AUDIT:
            raise ValueError(f'[{dataset_name}] 基准固定Type2缺少统一边界审计字段：{missing}。请先运行修改后的基准实验，再运行第一类实验。source={source_path}')
        return {'dataset': dataset_name, 'source_path': str(source_path), 'boundary_audit_required': False, 'boundary_all_pass': False, 'boundary_missing_columns': '|'.join(missing)}
    ratio = pd.to_numeric(type2_df['type2_boundary_area_ratio'], errors='coerce')
    keep = _normalize_bool_series(type2_df['type2_boundary_keep'])
    source = type2_df['type2_boundary_ratio_source'].fillna('').astype(str).str.strip()
    invalid_source_tokens = {'', 'not_available', 'disabled', 'none', 'nan'}
    invalid_source = source.str.lower().isin(invalid_source_tokens)
    threshold = float(config.MIN_FIXED_TYPE2_BOUNDARY_AREA_RATIO)
    bad_ratio_missing = ratio.isna()
    bad_ratio_threshold = ratio < threshold
    bad_keep = keep.isna() | ~keep.fillna(False)
    bad_source = invalid_source
    bad_any = bad_ratio_missing | bad_ratio_threshold | bad_keep | bad_source
    if bad_any.any():
        preview_cols = [col for col in [UNIQUE_ID_COL, SLIDE_TIME_COL, 'type2_boundary_area_ratio', 'type2_boundary_ratio_source', 'type2_boundary_keep', 'type2_boundary_filter_reason'] if col in type2_df.columns]
        preview = type2_df.loc[bad_any, preview_cols].head(20)
        raise ValueError(f'[{dataset_name}] 固定Type2未通过统一边界过滤审计：bad={int(bad_any.sum())}/{len(type2_df)}，ratio_missing={int(bad_ratio_missing.sum())}，ratio_below_{threshold:.2f}={int(bad_ratio_threshold.sum())}，keep_invalid={int(bad_keep.sum())}，source_invalid={int(bad_source.sum())}。\nsource={source_path}\n{preview.to_string(index=False)}')
    audit = {'dataset': str(dataset_name), 'source_path': str(source_path), 'type2_count': int(len(type2_df)), 'boundary_audit_required': bool(config.REQUIRE_FIXED_TYPE2_BOUNDARY_AUDIT), 'boundary_threshold': threshold, 'boundary_ratio_source': '|'.join(sorted(source.unique())), 'boundary_min_area_ratio': float(ratio.min()), 'boundary_mean_area_ratio': float(ratio.mean()), 'boundary_median_area_ratio': float(ratio.median()), 'boundary_ratio_missing_count': int(ratio.isna().sum()), 'boundary_keep_false_or_missing_count': int(bad_keep.sum()), 'boundary_invalid_source_count': int(bad_source.sum()), 'boundary_all_pass': True}
    return audit

def standardize_positive_sample_df(df, dataset_name):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if UNIQUE_ID_COL not in df.columns:
        lower_map = {str(c).lower().strip(): c for c in df.columns}
        if 'unique_id' in lower_map:
            df.rename(columns={lower_map['unique_id']: UNIQUE_ID_COL}, inplace=True)
        elif 'grid_id' in lower_map:
            df.rename(columns={lower_map['grid_id']: UNIQUE_ID_COL}, inplace=True)
        else:
            raise KeyError(f'{dataset_name} 正样本表缺少 {UNIQUE_ID_COL} 字段。当前字段={list(df.columns)}')
    if SLIDE_TIME_COL not in df.columns:
        raise KeyError(f'{dataset_name} 正样本表缺少 {SLIDE_TIME_COL} 字段。当前字段={list(df.columns)}')
    df[UNIQUE_ID_COL] = df[UNIQUE_ID_COL].apply(clean_id)
    df[SLIDE_TIME_COL] = df[SLIDE_TIME_COL].apply(clean_time_str)
    empty_uid_n = int((df[UNIQUE_ID_COL].astype(str).str.strip() == '').sum())
    bad_time_n = int(df[SLIDE_TIME_COL].isna().sum())
    if empty_uid_n > 0:
        raise ValueError(f'{dataset_name} 正样本表存在空 unique_id，数量={empty_uid_n}')
    if bad_time_n > 0:
        bad_rows = df[df[SLIDE_TIME_COL].isna()].head(10)
        print(f'❌ {dataset_name} 正样本表存在无法解析的滑坡发生时间，前10条如下：')
        print(bad_rows)
        raise ValueError(f'{dataset_name} 正样本表存在无法解析的滑坡发生时间，数量={bad_time_n}')
    return df

def expected_type2_count(n_pos):
    return int(n_pos * config.RATIO_BUFFER_OUT)

def init_rain_data():
    global valid_rain_dates
    valid_rain_dates.clear()
    tif_date_dict.clear()
    rain_dataset_cache.clear()
    rain_transform_cache.clear()
    rain_array_cache.clear()
    rain_crs_cache.clear()
    transformer_cache.clear()
    rain_data_cache.clear()
    load_rain_value_cache()
    print('🌧️ 扫描并预加载降雨TIF数据...')
    scan_rows = []
    if not os.path.exists(config.RAIN_TIF_DIR):
        print('⚠️ 未找到降雨文件夹，将启用随机时间兜底')
        pd.DataFrame([{'status': 'missing_folder', 'rain_tif_dir': config.RAIN_TIF_DIR, 'loaded_count': 0}]).to_csv(config.TYPE1_RAIN_SCAN_SUMMARY_CSV, index=False, encoding='utf-8-sig')
        return
    pat = re.compile('(\\d{4})(\\d{2})(\\d{2})')
    for f in os.listdir(config.RAIN_TIF_DIR):
        if f.endswith('.tif'):
            m = pat.search(f)
            if m:
                try:
                    dt = pd.Timestamp(datetime(int(m[1]), int(m[2]), int(m[3]))).normalize()
                    tif_date_dict[dt] = os.path.join(config.RAIN_TIF_DIR, f)
                except Exception:
                    pass
    for (dt, path) in tif_date_dict.items():
        try:
            src = rasterio.open(path)
            rain_dataset_cache[dt] = src
            rain_transform_cache[dt] = src.transform
            rain_array_cache[dt] = src.read(1)
            rain_crs_cache[dt] = src.crs
            scan_rows.append({'date': dt.strftime('%Y-%m-%d'), 'path': path, 'crs': str(src.crs), 'width': src.width, 'height': src.height, 'loaded': 1})
        except Exception as e:
            scan_rows.append({'date': dt.strftime('%Y-%m-%d'), 'path': path, 'crs': '', 'width': np.nan, 'height': np.nan, 'loaded': 0, 'error': str(e)})
    valid_rain_dates = sorted(rain_dataset_cache.keys())
    print(f'✅ 有效降雨日期：{len(valid_rain_dates)}，已预加载')
    print(f'✅ 当前Type1雨量窗口：{config.RAIN_WINDOW_NAME}，days={config.RAIN_FEATURE_DAYS}')
    if len(scan_rows) > 0:
        pd.DataFrame(scan_rows).to_csv(config.TYPE1_RAIN_SCAN_SUMMARY_CSV, index=False, encoding='utf-8-sig')

def build_grid_centroid(grid_gdf):
    global grid_centroid_dict
    grid_centroid_dict.clear()
    gdf_wgs84 = grid_gdf.to_crs(epsg=4326)
    centroids = gdf_wgs84.geometry.centroid
    grid_centroid_dict = dict(zip(gdf_wgs84[UNIQUE_ID_COL].apply(clean_id), zip(centroids.x, centroids.y)))

def load_rain_value_cache():
    global rain_data_cache
    if not config.ENABLE_RAIN_VALUE_DISK_CACHE:
        return
    cache_path = config.RAIN_VALUE_CACHE_PKL
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'rb') as f:
                loaded = pickle.load(f)
            if isinstance(loaded, dict):
                rain_data_cache.update(loaded)
                print(f'✅ 已加载降雨点值缓存：{cache_path} | 条目={len(loaded)}')
        except Exception as e:
            print(f'⚠️ 降雨点值缓存加载失败，将重新构建：{cache_path} | {e}')

def save_rain_value_cache(force=False):
    global rain_cache_dirty_count
    if not config.ENABLE_RAIN_VALUE_DISK_CACHE:
        return
    if not force and rain_cache_dirty_count < config.RAIN_CACHE_FLUSH_EVERY:
        return
    try:
        os.makedirs(os.path.dirname(config.RAIN_VALUE_CACHE_PKL), exist_ok=True)
        tmp_path = config.RAIN_VALUE_CACHE_PKL + '.tmp'
        with open(tmp_path, 'wb') as f:
            pickle.dump(rain_data_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, config.RAIN_VALUE_CACHE_PKL)
        print(f'💾 降雨点值缓存已保存：条目={len(rain_data_cache)} | path={config.RAIN_VALUE_CACHE_PKL}')
        rain_cache_dirty_count = 0
    except Exception as e:
        print(f'⚠️ 降雨点值缓存保存失败：{e}')

def make_rain_cache_key(gid, dt):
    return f"{clean_id(gid)}|{pd.Timestamp(dt).normalize().strftime('%Y%m%d')}"

def get_type1_sample_weight(layer):
    layer = str(layer).strip().upper()
    if layer == 'L':
        return float(config.TYPE1_WEIGHT_L)
    if layer == 'M':
        return float(config.TYPE1_WEIGHT_M)
    if layer == 'H':
        return float(config.TYPE1_WEIGHT_H)
    raise ValueError(f'非法Type1层级：{layer}')

def add_rain_features_to_final_df(final_df, dataset_name=''):
    if final_df is None or len(final_df) == 0:
        return final_df
    df = final_df.copy()
    print(f'\n🌧️ [{dataset_name}] 写入逐日降雨特征：{config.RAIN_OUTPUT_COLS}')
    rain_rows = []
    t0 = time.time()
    for (idx, row) in df.iterrows():
        vals = extract_rain_features(row[UNIQUE_ID_COL], row[SLIDE_TIME_COL])
        rain_rows.append({col: float(vals[i]) for (i, col) in enumerate(config.RAIN_OUTPUT_COLS)})
        if (idx + 1) % 1000 == 0:
            print(f'   [{dataset_name}] 已提取降雨：{idx + 1}/{len(df)}')
            save_rain_value_cache(force=False)
    rain_df = pd.DataFrame(rain_rows)
    for col in config.RAIN_OUTPUT_COLS:
        df[col] = rain_df[col].values
    save_rain_value_cache(force=False)
    print(f'✅ [{dataset_name}] 降雨特征写入完成，用时={time.time() - t0:.1f}s')
    return df

def get_split_checkpoint_paths(dataset_name):
    safe_name = str(dataset_name).replace('/', '_').replace('\\', '_')
    raw_path = os.path.join(config.CHECKPOINT_DIR, f'{safe_name}_raw_samples_checkpoint.csv')
    detail_path = os.path.join(config.CHECKPOINT_DIR, f'{safe_name}_type1_detail_checkpoint.csv')
    meta_path = os.path.join(config.CHECKPOINT_DIR, f'{safe_name}_checkpoint_meta.json')
    return (raw_path, detail_path, meta_path)

def save_split_checkpoint(dataset_name, final_raw, type1_detail_df, input_signature):
    (raw_path, detail_path, meta_path) = get_split_checkpoint_paths(dataset_name)
    try:
        final_raw.to_csv(raw_path, index=False, encoding='utf-8-sig')
        type1_detail_df.to_csv(detail_path, index=False, encoding='utf-8-sig')
        with open(meta_path, 'w', encoding='utf-8') as file:
            json.dump({'dataset': dataset_name, 'saved_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'raw_rows': int(len(final_raw)), 'detail_rows': int(len(type1_detail_df)), 'method': config.ABLATION_TYPE, 'checkpoint_signature_version': config.CHECKPOINT_SIGNATURE_VERSION, 'input_signature': str(input_signature)}, file, ensure_ascii=False, indent=2)
        print(f'💾 [{dataset_name}] split级断点已保存：{raw_path} | signature={str(input_signature)[:16]}...')
    except Exception as error:
        print(f'⚠️ [{dataset_name}] split级断点保存失败：{error}')

def load_split_checkpoint_if_exists(dataset_name, expected_input_signature):
    if not config.ENABLE_RESUME:
        return None
    (raw_path, detail_path, meta_path) = get_split_checkpoint_paths(dataset_name)
    if not (os.path.exists(raw_path) and os.path.exists(detail_path) and os.path.exists(meta_path)):
        return None
    try:
        with open(meta_path, 'r', encoding='utf-8') as file:
            meta = json.load(file)
        actual_signature = str(meta.get('input_signature', '')).strip()
        actual_version = str(meta.get('checkpoint_signature_version', '')).strip()
        signature_match = actual_signature == str(expected_input_signature) and actual_version == str(config.CHECKPOINT_SIGNATURE_VERSION)
        if not signature_match:
            print(f"♻️ [{dataset_name}] 检测到旧断点已失效，不复用：old_signature={actual_signature[:16] or 'missing'}... | new_signature={str(expected_input_signature)[:16]}... | old_version={actual_version or 'missing'}")
            return None
        raw_df = read_csv_robust(raw_path, name=f'{dataset_name} raw断点')
        detail_df = read_csv_robust(detail_path, name=f'{dataset_name} Type1断点')
        print(f'✅ [{dataset_name}] 命中同输入签名断点，跳过重复负样本选择：raw={len(raw_df)} detail={len(detail_df)}')
        return (raw_df, detail_df)
    except Exception as error:
        print(f'⚠️ [{dataset_name}] 断点读取失败，将重新构建：{error}')
        return None

def get_rain_value(gid, dt):
    global rain_cache_dirty_count
    dt = pd.Timestamp(dt).normalize()
    key = make_rain_cache_key(gid, dt)
    if key in rain_data_cache:
        return rain_data_cache[key]
    if gid not in grid_centroid_dict or dt not in rain_dataset_cache:
        rain_data_cache[key] = 0.0
        rain_cache_dirty_count += 1
        return 0.0
    (lon, lat) = grid_centroid_dict[gid]
    try:
        transform = rain_transform_cache[dt]
        arr = rain_array_cache[dt]
        src_crs = rain_crs_cache.get(dt, None)
        (x, y) = (lon, lat)
        if src_crs is not None:
            crs_obj = CRS.from_user_input(src_crs)
            epsg_code = crs_obj.to_epsg()
            if epsg_code != 4326:
                transformer = get_transformer(crs_obj)
                (x, y) = transformer.transform(lon, lat)
        (r, c) = rowcol(transform, x, y)
        if 0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]:
            val = float(arr[r, c])
            if not np.isfinite(val):
                val = 0.0
        else:
            val = 0.0
        rain_data_cache[key] = max(0.0, val)
    except Exception:
        rain_data_cache[key] = 0.0
    rain_cache_dirty_count += 1
    if rain_cache_dirty_count >= config.RAIN_CACHE_FLUSH_EVERY:
        save_rain_value_cache(force=False)
    return rain_data_cache[key]

def extract_rain_features(gid, dt):
    if isinstance(dt, str):
        dt = pd.to_datetime(dt)
    dt = pd.Timestamp(dt).normalize()
    dates = [dt - timedelta(days=d) for d in config.RAIN_FEATURE_DAYS]
    values = np.array([get_rain_value(gid, d) for d in dates], dtype=float)
    if len(values) != len(config.RAIN_FEATURE_DAYS):
        raise ValueError(f'降雨特征长度错误：实际={len(values)}，期望={len(config.RAIN_FEATURE_DAYS)}')
    return values

def load_fixed_type2_from_baseline(final_table_path, dataset_name):
    if not os.path.exists(final_table_path):
        raise FileNotFoundError(f'未找到基准实验最终文件：{final_table_path}')
    df = read_table_robust(final_table_path, name=f'{dataset_name} 基准实验固定Type2文件', required_cols=['负样本类别'])
    if '负样本类别' not in df.columns:
        raise KeyError(f"基准实验文件缺少 '负样本类别' 列：{final_table_path}")
    type2 = df[df['负样本类别'] == config.TYPE2_NEG_TYPE].copy()
    keep_cols = [UNIQUE_ID_COL, SLIDE_TIME_COL, LONGITUDE_COL, LATITUDE_COL, '样本类型', '负样本类别', 'dataset', SLIDE_LABEL_COL, 'type2_boundary_geometry_area_m2', 'type2_boundary_area_ratio', 'type2_boundary_ratio_source', 'type2_boundary_reference_area_m2', 'type2_boundary_candidate', 'type2_boundary_keep', 'type2_boundary_filter_reason', 'in_city_area_ratio', 'in_city_area_m2', 'grid_area_m2', 'is_valid_for_negative_sampling']
    keep_cols = [col for col in keep_cols if col in type2.columns]
    type2 = type2[keep_cols].copy()
    type2[UNIQUE_ID_COL] = type2[UNIQUE_ID_COL].apply(clean_id)
    type2[SLIDE_TIME_COL] = type2[SLIDE_TIME_COL].apply(clean_time_str)
    type2['样本类型'] = '负样本'
    type2['负样本类别'] = config.TYPE2_NEG_TYPE
    type2['dataset'] = dataset_name
    type2[SLIDE_LABEL_COL] = 0
    type2 = type2.reset_index(drop=True)
    boundary_audit = validate_fixed_type2_boundary(type2, dataset_name=dataset_name, source_path=final_table_path)
    type2.attrs['boundary_audit'] = boundary_audit
    type2.attrs['source_sha256'] = sha256_file(final_table_path)
    print(f"✅ [{dataset_name}] 固定Type2统一边界审计通过：count={len(type2)} | min_ratio={boundary_audit['boundary_min_area_ratio']:.6f} | source={boundary_audit['boundary_ratio_source']}")
    return type2

def assert_fixed_type2(type2_df, n_pos, dataset_name):
    expected = expected_type2_count(n_pos)
    actual = len(type2_df)
    if actual != expected:
        raise ValueError(f'[{dataset_name}] 固定Type2数量错误：实际={actual}，期望={expected}。请检查基准实验输出是否为1正:2个Type2。')
    if actual == 0:
        raise ValueError(f'[{dataset_name}] 固定Type2为空。')
    if not (type2_df['负样本类别'] == config.TYPE2_NEG_TYPE).all():
        raise ValueError(f'[{dataset_name}] Type2中存在非 {config.TYPE2_NEG_TYPE} 的记录。')
    if not (type2_df['样本类型'] == '负样本').all():
        raise ValueError(f'[{dataset_name}] Type2中存在非负样本记录。')
    if not (type2_df[SLIDE_LABEL_COL] == 0).all():
        raise ValueError(f'[{dataset_name}] Type2标签存在非0记录。')
    if not (type2_df['dataset'] == dataset_name).all():
        raise ValueError(f'[{dataset_name}] Type2 dataset字段错误。')
    if type2_df[UNIQUE_ID_COL].isna().any() or (type2_df[UNIQUE_ID_COL].astype(str).str.strip() == '').any():
        raise ValueError(f'[{dataset_name}] Type2存在空unique_id。')
    if type2_df[SLIDE_TIME_COL].isna().any():
        raise ValueError(f'[{dataset_name}] Type2存在空滑坡发生时间。')
    validate_fixed_type2_boundary(type2_df, dataset_name=dataset_name, source_path=f'loaded_fixed_type2::{dataset_name}')
    print(f'✅ [{dataset_name}] 固定Type2校验通过：数量={actual}，统一边界面积比例阈值>={config.MIN_FIXED_TYPE2_BOUNDARY_AREA_RATIO:.2f}')

def assert_type1_integrity(pos_samples, neg_type1, type1_detail_df, dataset_name):
    n_pos = len(pos_samples)
    expected_total = expected_type1_count(n_pos)
    actual_total = len(neg_type1)
    if actual_total != expected_total:
        raise ValueError(f'[{dataset_name}] Type1总数量错误：实际={actual_total}，期望={expected_total}')
    if actual_total == 0:
        raise ValueError(f'[{dataset_name}] Type1为空。')
    if not (neg_type1['样本类型'] == '负样本').all():
        raise ValueError(f'[{dataset_name}] Type1中存在非负样本记录。')
    if not (neg_type1['负样本类别'] == config.TYPE1_NEG_TYPE).all():
        raise ValueError(f'[{dataset_name}] Type1负样本类别错误。')
    if not (neg_type1[SLIDE_LABEL_COL] == 0).all():
        raise ValueError(f'[{dataset_name}] Type1标签存在非0记录。')
    if not (neg_type1['dataset'] == dataset_name).all():
        raise ValueError(f'[{dataset_name}] Type1 dataset字段错误。')
    pos_grids = set(pos_samples[UNIQUE_ID_COL].astype(str))
    neg_grids = set(neg_type1[UNIQUE_ID_COL].astype(str))
    extra_grids = neg_grids - pos_grids
    if len(extra_grids) > 0:
        raise ValueError(f'[{dataset_name}] Type1存在不属于正样本网格的记录，异常网格示例：{list(extra_grids)[:10]}')
    n_rounds = int(config.RATIO_SAME_GRID)
    extra_ratio = float(config.RATIO_SAME_GRID) - n_rounds
    pos_count_by_grid = pos_samples.groupby(UNIQUE_ID_COL).size().astype(int)
    neg_count_by_grid = neg_type1.groupby(UNIQUE_ID_COL).size().astype(int)
    check_df = pd.DataFrame({'pos_count': pos_count_by_grid, 'type1_neg_count': neg_count_by_grid}).fillna(0)
    check_df['pos_count'] = check_df['pos_count'].astype(int)
    check_df['type1_neg_count'] = check_df['type1_neg_count'].astype(int)
    if extra_ratio <= 1e-08:
        check_df['expected_type1_neg_count'] = check_df['pos_count'] * n_rounds
        bad = check_df[check_df['type1_neg_count'] != check_df['expected_type1_neg_count']]
        if len(bad) > 0:
            print(f'❌ [{dataset_name}] Type1同网格数量校验失败：')
            print(bad)
            raise ValueError(f'[{dataset_name}] Type1同网格负样本数量与正样本数量不一致。')
        print(f'✅ [{dataset_name}] Type1同网格数量校验通过：每个正样本网格 Type1数量 = 正样本数量 × {n_rounds}')
    else:
        check_df['minimum_expected_type1_neg_count'] = check_df['pos_count'] * n_rounds
        bad = check_df[check_df['type1_neg_count'] < check_df['minimum_expected_type1_neg_count']]
        if len(bad) > 0:
            print(f'❌ [{dataset_name}] Type1基础轮次数量不足：')
            print(bad)
            raise ValueError(f'[{dataset_name}] Type1基础整数轮配对数量不足。')
        print(f'✅ [{dataset_name}] Type1非整数比例基础轮次校验通过。')
    pos_time_pairs = set(zip(pos_samples[UNIQUE_ID_COL].astype(str), pd.to_datetime(pos_samples[SLIDE_TIME_COL]).dt.normalize()))
    neg_time_pairs = set(zip(neg_type1[UNIQUE_ID_COL].astype(str), pd.to_datetime(neg_type1[SLIDE_TIME_COL]).dt.normalize()))
    overlap_pairs = pos_time_pairs.intersection(neg_time_pairs)
    if len(overlap_pairs) > 0:
        raise ValueError(f'[{dataset_name}] Type1存在与正样本同网格同日期记录，数量={len(overlap_pairs)}')
    type1_check = neg_type1.copy()
    type1_check[SLIDE_TIME_COL] = pd.to_datetime(type1_check[SLIDE_TIME_COL], errors='coerce').dt.normalize()
    duplicate_mask = type1_check.duplicated(subset=[UNIQUE_ID_COL, SLIDE_TIME_COL], keep=False)
    if duplicate_mask.any():
        duplicate_rows = type1_check.loc[duplicate_mask, [UNIQUE_ID_COL, SLIDE_TIME_COL]].sort_values([UNIQUE_ID_COL, SLIDE_TIME_COL])
        print(duplicate_rows.head(20))
        raise ValueError(f'[{dataset_name}] Type1存在重复grid-date，涉及记录数={int(duplicate_mask.sum())}')
    if len(type1_detail_df) > 0 and 'day_gap' in type1_detail_df.columns:
        gap_series = pd.to_numeric(type1_detail_df['day_gap'], errors='coerce')
        bad_gap = type1_detail_df[gap_series <= config.SAFE_DAY_WINDOW]
        if len(bad_gap) > 0:
            print(bad_gap.head(20))
            raise ValueError(f'[{dataset_name}] Type1存在未满足时间远离条件的样本，数量={len(bad_gap)}')
    print(f'✅ [{dataset_name}] Type1完整性校验通过。')

def assert_final_dataset_integrity(final_df, n_pos, dataset_name):
    expected_type1 = expected_type1_count(n_pos)
    expected_type2 = expected_type2_count(n_pos)
    expected_total = n_pos + expected_type1 + expected_type2
    if len(final_df) != expected_total:
        raise ValueError(f'[{dataset_name}] 最终样本总量错误：实际={len(final_df)}，期望={expected_total}')
    label_counts = final_df[SLIDE_LABEL_COL].value_counts().to_dict()
    if label_counts.get(1, 0) != n_pos:
        raise ValueError(f'[{dataset_name}] 正样本数量错误：实际={label_counts.get(1, 0)}，期望={n_pos}')
    expected_neg = expected_type1 + expected_type2
    if label_counts.get(0, 0) != expected_neg:
        raise ValueError(f'[{dataset_name}] 负样本数量错误：实际={label_counts.get(0, 0)}，期望={expected_neg}')
    neg_type_counts = final_df.loc[final_df[SLIDE_LABEL_COL] == 0, '负样本类别'].value_counts().to_dict()
    if neg_type_counts.get(config.TYPE1_NEG_TYPE, 0) != expected_type1:
        raise ValueError(f'[{dataset_name}] Type1最终数量错误：实际={neg_type_counts.get(config.TYPE1_NEG_TYPE, 0)}，期望={expected_type1}')
    if neg_type_counts.get(config.TYPE2_NEG_TYPE, 0) != expected_type2:
        raise ValueError(f'[{dataset_name}] Type2最终数量错误：实际={neg_type_counts.get(config.TYPE2_NEG_TYPE, 0)}，期望={expected_type2}')
    if final_df[UNIQUE_ID_COL].isna().any():
        raise ValueError(f'[{dataset_name}] 最终样本存在空unique_id。')
    if final_df[SLIDE_TIME_COL].isna().any():
        raise ValueError(f'[{dataset_name}] 最终样本存在空滑坡发生时间。')
    print(f'✅ [{dataset_name}] 最终样本完整性校验通过：正样本={n_pos}，Type1={expected_type1}，Type2={expected_type2}，总数={expected_total}')

def assert_feature_fusion_integrity(samples_df, final_df, dataset_name):
    if len(final_df) != len(samples_df):
        raise ValueError(f'[{dataset_name}] 静态特征融合后行数变化：融合前={len(samples_df)}，融合后={len(final_df)}')
    if final_df['sample_id'].duplicated().any():
        dup_n = int(final_df['sample_id'].duplicated().sum())
        raise ValueError(f'[{dataset_name}] sample_id存在重复，重复数量={dup_n}')
    if final_df[UNIQUE_ID_COL].isna().any():
        raise ValueError(f'[{dataset_name}] 融合后unique_id存在缺失。')
    if final_df[SLIDE_LABEL_COL].isna().any():
        raise ValueError(f'[{dataset_name}] 融合后标签存在缺失。')
    bad_label = ~final_df[SLIDE_LABEL_COL].isin([0, 1])
    if bad_label.any():
        raise ValueError(f'[{dataset_name}] 融合后标签存在非0/1值。')
    print(f'✅ [{dataset_name}] 静态特征融合校验通过。')


def make_rps_target_layers(n_pairs, dataset_name):
    n_low = int(round(n_pairs * config.RPS_RATIO_LOW))
    n_mid = int(round(n_pairs * config.RPS_RATIO_MID))
    n_high = n_pairs - n_low - n_mid
    layers = ['L'] * n_low + ['M'] * n_mid + ['H'] * n_high
    dataset_offset = sum((ord(ch) for ch in str(dataset_name)))
    rng = random.Random(config.RANDOM_SEED + dataset_offset)
    rng.shuffle(layers)
    return layers

def classify_rps_layer(rain_sum, q_low, q_mid, q_high):
    if pd.isna(rain_sum):
        return 'Invalid'
    if rain_sum <= q_low:
        return 'L'
    if rain_sum <= q_mid:
        return 'M'
    if config.RPS_EXCLUDE_ABOVE_HIGH_Q:
        if rain_sum <= q_high:
            return 'H'
        return 'ExtremeAboveQ90'
    return 'H'

def validate_rps_thresholds(rps_thresholds):
    if not isinstance(rps_thresholds, dict):
        raise TypeError('rps_thresholds 必须是包含 q40/q75/q90 的字典。')
    missing = [key for key in ['q40', 'q75', 'q90'] if key not in rps_thresholds]
    if missing:
        raise KeyError(f'rps_thresholds 缺少字段：{missing}')
    q40 = float(rps_thresholds['q40'])
    q75 = float(rps_thresholds['q75'])
    q90 = float(rps_thresholds['q90'])
    if not np.isfinite([q40, q75, q90]).all():
        raise ValueError(f'训练集RPS冻结阈值存在非有限值：{rps_thresholds}')
    if not q40 <= q75 <= q90:
        raise ValueError(f'训练集RPS冻结阈值顺序错误：q40={q40}, q75={q75}, q90={q90}')
    return {'q40': q40, 'q75': q75, 'q90': q90}


def build_rps_candidate_table(gid, slide_dt, exclude_times, start_year, end_year, rps_thresholds):
    slide_dt = pd.Timestamp(slide_dt).normalize()
    exclude_times = normalize_time_list(exclude_times)
    exclude_time_set = set(exclude_times)
    rows = []
    for cand_dt in valid_rain_dates:
        cand_dt = pd.Timestamp(cand_dt).normalize()
        if not start_year <= cand_dt.year <= end_year:
            continue
        if config.RPS_USE_FLOOD_SEASON_ONLY and cand_dt.month not in config.FLOOD_SEASON_MONTHS:
            continue
        if cand_dt in exclude_time_set:
            continue
        if len(exclude_times) > 0:
            min_gap_to_any_slide = min((abs((cand_dt - ex_dt).days) for ex_dt in exclude_times))
        else:
            min_gap_to_any_slide = abs((cand_dt - slide_dt).days)
        current_gap = abs((cand_dt - slide_dt).days)
        if current_gap <= config.SAFE_DAY_WINDOW:
            continue
        if min_gap_to_any_slide <= config.SAFE_DAY_WINDOW:
            continue
        rain_feat = extract_rain_features(gid, cand_dt)
        rain_sum = float(np.sum(rain_feat))
        rows.append({'candidate_dt': cand_dt, 'candidate_rain_sum': rain_sum, 'day_gap': current_gap, 'min_gap_to_any_slide_same_grid': min_gap_to_any_slide})
    cand_df = pd.DataFrame(rows)
    if len(cand_df) == 0:
        return cand_df
    frozen_thresholds = validate_rps_thresholds(rps_thresholds)
    q_low = frozen_thresholds['q40']
    q_mid = frozen_thresholds['q75']
    q_high = frozen_thresholds['q90']
    cand_df['rps_q40'] = q_low
    cand_df['rps_q75'] = q_mid
    cand_df['rps_q90'] = q_high
    cand_df['rps_layer'] = cand_df['candidate_rain_sum'].apply(lambda x: classify_rps_layer(x, q_low, q_mid, q_high))
    cand_df = cand_df[cand_df['rps_layer'].isin(['L', 'M', 'H'])].copy()
    return cand_df

def choose_from_rps_layer(cand_df, target_layer):
    if cand_df is None or len(cand_df) == 0:
        return (None, 'None', 'no_valid_candidate')
    target_layer = str(target_layer).strip().upper()
    nohard_mode = float(getattr(config, 'RPS_RATIO_HIGH', 0.0)) <= 1e-12
    layer_order = [target_layer]
    if config.RPS_ALLOW_LAYER_FALLBACK:
        if nohard_mode:
            if target_layer == 'L':
                layer_order += ['M']
            elif target_layer == 'M':
                layer_order += ['L']
            elif target_layer == 'H':
                layer_order += ['M', 'L']
            else:
                layer_order += ['L', 'M']
        elif target_layer == 'L':
            layer_order += ['M', 'H']
        elif target_layer == 'M':
            layer_order += ['L', 'H']
        elif target_layer == 'H':
            layer_order += ['M', 'L']
        else:
            layer_order += ['L', 'M', 'H']
    layer_order_unique = []
    for layer in layer_order:
        if layer not in layer_order_unique:
            layer_order_unique.append(layer)
    if nohard_mode:
        layer_order_unique = [layer for layer in layer_order_unique if layer != 'H']
    for layer in layer_order_unique:
        sub = cand_df[cand_df['rps_layer'].astype(str).str.upper() == layer].copy()
        if len(sub) == 0:
            continue
        sub['candidate_rain_sum'] = pd.to_numeric(sub['candidate_rain_sum'], errors='coerce')
        sub['min_gap_to_any_slide_same_grid'] = pd.to_numeric(sub['min_gap_to_any_slide_same_grid'], errors='coerce')
        sub = sub.dropna(subset=['candidate_rain_sum'])
        if len(sub) == 0:
            continue
        q40_series = pd.to_numeric(sub['rps_q40'], errors='coerce').dropna()
        q75_series = pd.to_numeric(sub['rps_q75'], errors='coerce').dropna()
        q90_series = pd.to_numeric(sub['rps_q90'], errors='coerce').dropna()
        if len(q40_series) == 0 or len(q75_series) == 0 or len(q90_series) == 0:
            continue
        q_low = float(q40_series.iloc[0])
        q_mid = float(q75_series.iloc[0])
        q_high = float(q90_series.iloc[0])
        if layer == 'H':
            target_rain = (q_mid + q_high) / 2.0
        else:
            target_rain = float(sub['candidate_rain_sum'].median())
        sub['_rain_distance_to_layer_target'] = (sub['candidate_rain_sum'] - target_rain).abs()
        sub['min_gap_to_any_slide_same_grid'] = sub['min_gap_to_any_slide_same_grid'].fillna(-1)
        sub = sub.sort_values(by=['_rain_distance_to_layer_target', 'min_gap_to_any_slide_same_grid'], ascending=[True, False])
        chosen = sub.iloc[0].copy()
        if layer == target_layer:
            selection_reason = f'target_{target_layer}_selected_{layer}'
        else:
            selection_reason = f'fallback_from_{target_layer}_to_{layer}'
        selection_reason = f'{selection_reason}_nohard_{int(nohard_mode)}'
        return (chosen, layer, selection_reason)
    return (None, 'None', f'no_candidate_in_allowed_layers_nohard_{int(nohard_mode)}')

def select_negative_time_unified(gid, slide_dt, exclude_times, start_year, end_year, rps_thresholds, target_layer='M', used_type1_dates=None):
    if isinstance(slide_dt, str):
        slide_dt = pd.to_datetime(slide_dt)
    slide_dt = pd.Timestamp(slide_dt).normalize()
    exclude_times = normalize_time_list(exclude_times)
    pos_rain_feat = extract_rain_features(gid, slide_dt)
    pos_rain_sum = float(np.sum(pos_rain_feat))
    if len(valid_rain_dates) == 0:
        return (pd.NaT, 'no_valid_rain_data', {'gid': gid, 'slide_dt': slide_dt, 'selected_dt': pd.NaT, 'day_gap': np.nan, 'pos_rain_sum': pos_rain_sum, 'candidate_rain_sum': np.nan, 'target_layer': target_layer, 'selected_layer': 'None', 'rps_q40': np.nan, 'rps_q75': np.nan, 'rps_q90': np.nan, 'safe_candidate_count': 0, 'rps_L_count': 0, 'rps_M_count': 0, 'rps_H_count': 0, 'note': 'no_valid_rain_dates'})
    cand_df = build_rps_candidate_table(gid=gid, slide_dt=slide_dt, exclude_times=exclude_times, start_year=start_year, end_year=end_year, rps_thresholds=rps_thresholds)
    if cand_df is None or len(cand_df) == 0:
        return (pd.NaT, 'no_rps_candidate', {'gid': gid, 'slide_dt': slide_dt, 'selected_dt': pd.NaT, 'day_gap': np.nan, 'pos_rain_sum': pos_rain_sum, 'candidate_rain_sum': np.nan, 'target_layer': target_layer, 'selected_layer': 'None', 'rps_q40': np.nan, 'rps_q75': np.nan, 'rps_q90': np.nan, 'safe_candidate_count': 0, 'rps_L_count': 0, 'rps_M_count': 0, 'rps_H_count': 0, 'note': 'no_candidate_after_time_and_rps_filter'})
    if used_type1_dates:
        used_date_set = {pd.Timestamp(dt).normalize() for dt in used_type1_dates if pd.notna(dt)}
        cand_df = cand_df[~cand_df['candidate_dt'].isin(used_date_set)].copy()
    if len(cand_df) == 0:
        return (pd.NaT, 'no_rps_candidate_after_used_date_filter', {'gid': gid, 'slide_dt': slide_dt, 'selected_dt': pd.NaT, 'day_gap': np.nan, 'pos_rain_sum': pos_rain_sum, 'candidate_rain_sum': np.nan, 'target_layer': target_layer, 'selected_layer': 'None', 'rps_q40': np.nan, 'rps_q75': np.nan, 'rps_q90': np.nan, 'safe_candidate_count': 0, 'rps_L_count': 0, 'rps_M_count': 0, 'rps_H_count': 0, 'note': 'no_candidate_after_used_date_filter'})
    (chosen, selected_layer, layer_reason) = choose_from_rps_layer(cand_df, target_layer)
    layer_counts = cand_df['rps_layer'].value_counts().to_dict()
    if chosen is None:
        return (pd.NaT, 'no_rps_layer_candidate', {'gid': gid, 'slide_dt': slide_dt, 'selected_dt': pd.NaT, 'day_gap': np.nan, 'pos_rain_sum': pos_rain_sum, 'candidate_rain_sum': np.nan, 'target_layer': target_layer, 'selected_layer': 'None', 'rps_q40': float(cand_df['rps_q40'].iloc[0]) if len(cand_df) > 0 else np.nan, 'rps_q75': float(cand_df['rps_q75'].iloc[0]) if len(cand_df) > 0 else np.nan, 'rps_q90': float(cand_df['rps_q90'].iloc[0]) if len(cand_df) > 0 else np.nan, 'safe_candidate_count': len(cand_df), 'rps_L_count': int(layer_counts.get('L', 0)), 'rps_M_count': int(layer_counts.get('M', 0)), 'rps_H_count': int(layer_counts.get('H', 0)), 'note': 'all_rps_layers_empty'})
    if selected_layer == target_layer:
        source_tag = f'rps_{selected_layer}_target_layer'
    else:
        source_tag = f'rps_{selected_layer}_fallback_from_{target_layer}'
    return (chosen['candidate_dt'], source_tag, {'gid': gid, 'slide_dt': slide_dt, 'selected_dt': chosen['candidate_dt'], 'day_gap': chosen['day_gap'], 'pos_rain_sum': pos_rain_sum, 'candidate_rain_sum': float(chosen['candidate_rain_sum']), 'target_layer': target_layer, 'selected_layer': selected_layer, 'layer_reason': layer_reason, 'rps_q40': float(chosen['rps_q40']), 'rps_q75': float(chosen['rps_q75']), 'rps_q90': float(chosen['rps_q90']), 'safe_candidate_count': len(cand_df), 'rps_L_count': int(layer_counts.get('L', 0)), 'rps_M_count': int(layer_counts.get('M', 0)), 'rps_H_count': int(layer_counts.get('H', 0)), 'min_gap_to_any_slide_same_grid': chosen.get('min_gap_to_any_slide_same_grid', np.nan), 'note': f'selected_by_type1_rps352_{layer_reason}'})


def build_final_table_robust(samples_df, static_df, dataset_name='Train'):
    if samples_df.empty:
        print(f'⚠️ {dataset_name} 为空，跳过特征融合。')
        return pd.DataFrame()
    print(f'\n===== [{dataset_name}] 融合静态特征 =====')
    static_df = static_df.copy()
    static_df.columns = [str(c).strip() for c in static_df.columns]
    static_df[UNIQUE_ID_COL] = static_df[UNIQUE_ID_COL].apply(clean_id)
    leakage_or_base_cols = {UNIQUE_ID_COL, SLIDE_LABEL_COL, SLIDE_TIME_COL, '样本类型', '负样本类别', 'dataset', 'sample_id', 'ablation_type', 'sample_weight', LONGITUDE_COL, LATITUDE_COL, 'type2_boundary_geometry_area_m2', 'type2_boundary_area_ratio', 'type2_boundary_ratio_source', 'type2_boundary_reference_area_m2', 'type2_boundary_candidate', 'type2_boundary_keep', 'type2_boundary_filter_reason', 'in_city_area_ratio', 'in_city_area_m2', 'grid_area_m2', 'is_valid_for_negative_sampling'}
    all_feature_cols = [col for col in static_df.columns if col not in leakage_or_base_cols]
    all_sample_ids = samples_df[UNIQUE_ID_COL].tolist()
    sample_features = get_feature_by_id(all_sample_ids, static_df, UNIQUE_ID_COL, all_feature_cols)
    base_cols = [UNIQUE_ID_COL, SLIDE_TIME_COL, '样本类型', '负样本类别', SLIDE_LABEL_COL, 'sample_weight', LONGITUDE_COL, LATITUDE_COL, 'dataset', 'type2_boundary_geometry_area_m2', 'type2_boundary_area_ratio', 'type2_boundary_ratio_source', 'type2_boundary_reference_area_m2', 'type2_boundary_candidate', 'type2_boundary_keep', 'type2_boundary_filter_reason', 'in_city_area_ratio', 'in_city_area_m2', 'grid_area_m2', 'is_valid_for_negative_sampling']
    actual_base_cols = [c for c in base_cols if c in samples_df.columns]
    base_df = samples_df[actual_base_cols].copy().reset_index(drop=True)
    final_df = pd.concat([base_df, sample_features], axis=1)
    final_df['dataset'] = dataset_name
    final_df['ablation_type'] = config.ABLATION_TYPE
    final_df = add_rain_features_to_final_df(final_df, dataset_name)
    final_df['sample_id'] = [generate_sample_id(idx, row[UNIQUE_ID_COL], row['样本类型'], row.get('负样本类别', '')) for (idx, (_, row)) in enumerate(final_df.iterrows())]
    final_df = final_df.loc[:, ~final_df.columns.duplicated(keep='first')]
    assert_feature_fusion_integrity(samples_df, final_df, dataset_name)
    print(f'✅ [{dataset_name}] 完成 | 行数：{len(final_df)} | 列数：{len(final_df.columns)}')
    return final_df

def save_data(df, csv_path, xlsx_path=None, title='数据'):
    if df.empty:
        print(f'⚠️ {title} 为空，不保存。')
        return
    df_out = df.copy()
    num_cols = df_out.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        df_out[num_cols] = df_out[num_cols].round(4)
    df_out.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f'✅ CSV: {os.path.basename(csv_path)}')
    if xlsx_path:
        try:
            with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
                df_out.to_excel(writer, sheet_name='Data', index=False)
            print(f'✅ XLSX: {os.path.basename(xlsx_path)}')
        except Exception:
            df_out.to_excel(xlsx_path, index=False)

def assert_rain_columns_ready(df, title='最终样本'):
    missing = [c for c in config.RAIN_OUTPUT_COLS if c not in df.columns]
    if missing:
        raise KeyError(f'{title} 缺少逐日降雨列：{missing}。说明负样本选择脚本没有真正完成降雨提取写入，禁止继续输出最终文件。')
    rain_na = df[config.RAIN_OUTPUT_COLS].isna().mean()
    bad_cols = rain_na[rain_na > 0.5]
    if len(bad_cols) > 0:
        raise ValueError(f'{title} 中部分降雨列缺失率过高：{bad_cols.to_dict()}。请检查降雨TIF覆盖范围、网格坐标或日期范围。')
    print(f'✅ {title} 降雨列检查通过：{config.RAIN_OUTPUT_COLS}')
    print('   降雨列缺失率：')
    print(rain_na.to_string())

def save_with_rain_outputs(train_final, val_final, test_final, all_combined):
    assert_rain_columns_ready(train_final, 'Train最终样本')
    assert_rain_columns_ready(val_final, 'Val最终样本')
    assert_rain_columns_ready(test_final, 'Test最终样本')
    assert_rain_columns_ready(all_combined, '全量最终样本')
    save_data(train_final, config.TRAIN_CSV)
    save_data(val_final, config.VAL_CSV)
    save_data(test_final, config.TEST_CSV)
    save_data(all_combined, config.ALL_CSV, config.ALL_XLSX, '全量汇总_兼容原文件名')
    save_data(train_final, config.TRAIN_WITH_RAIN_CSV, config.TRAIN_WITH_RAIN_XLSX, '训练集_带降雨')
    save_data(val_final, config.VAL_WITH_RAIN_CSV, config.VAL_WITH_RAIN_XLSX, '验证集_带降雨')
    save_data(test_final, config.TEST_WITH_RAIN_CSV, config.TEST_WITH_RAIN_XLSX, '测试集_带降雨')
    save_data(all_combined, config.ALL_WITH_RAIN_CSV, config.ALL_WITH_RAIN_XLSX, '全量汇总_带降雨')
    required_outputs = [config.TRAIN_WITH_RAIN_XLSX, config.VAL_WITH_RAIN_XLSX, config.TEST_WITH_RAIN_XLSX, config.ALL_WITH_RAIN_XLSX]
    missing_files = [p for p in required_outputs if not os.path.exists(p)]
    if missing_files:
        raise FileNotFoundError(f'带降雨输出文件保存失败：{missing_files}')
    print('✅ 负样本选择 + 降雨提取最终输出已全部生成：')
    for p in required_outputs:
        print(f'   {p}')

def allocate_layer_quotas(n_samples, ratios):
    layers = ['L', 'M', 'H']
    values = {layer: float(ratios.get(layer, 0.0)) for layer in layers}
    if any((v < -1e-12 for v in values.values())):
        raise ValueError(f'RPS比例不能为负：{values}')
    total_ratio = sum(values.values())
    if not np.isclose(total_ratio, 1.0, atol=1e-09):
        raise ValueError(f'RPS比例和必须为1，当前={total_ratio} | {values}')
    raw = {layer: n_samples * values[layer] for layer in layers}
    quotas = {layer: int(np.floor(raw[layer])) for layer in layers}
    remaining = int(n_samples - sum(quotas.values()))
    order = sorted(layers, key=lambda layer: (-(raw[layer] - quotas[layer]), layers.index(layer)))
    for layer in order[:remaining]:
        quotas[layer] += 1
    if sum(quotas.values()) != int(n_samples):
        raise RuntimeError(f'整数配额计算失败：n={n_samples}, quotas={quotas}')
    return quotas

class _FlowEdge:
    __slots__ = ('to', 'rev', 'cap', 'original_cap', 'meta')

    def __init__(self, to, rev, cap, meta=None):
        self.to = int(to)
        self.rev = int(rev)
        self.cap = int(cap)
        self.original_cap = int(cap)
        self.meta = meta

class _Dinic:

    def __init__(self, n):
        self.graph = [[] for _ in range(int(n))]

    def add_edge(self, src, dst, cap, meta=None):
        forward = _FlowEdge(dst, len(self.graph[dst]), cap, meta=meta)
        backward = _FlowEdge(src, len(self.graph[src]), 0, meta=None)
        self.graph[src].append(forward)
        self.graph[dst].append(backward)

    def max_flow(self, source, sink):
        flow = 0
        n = len(self.graph)
        while True:
            level = [-1] * n
            level[source] = 0
            queue = deque([source])
            while queue:
                v = queue.popleft()
                for edge in self.graph[v]:
                    if edge.cap > 0 and level[edge.to] < 0:
                        level[edge.to] = level[v] + 1
                        queue.append(edge.to)
            if level[sink] < 0:
                break
            it = [0] * n

            def dfs(v, pushed):
                if v == sink:
                    return pushed
                while it[v] < len(self.graph[v]):
                    edge = self.graph[v][it[v]]
                    if edge.cap > 0 and level[edge.to] == level[v] + 1:
                        result = dfs(edge.to, min(pushed, edge.cap))
                        if result > 0:
                            edge.cap -= result
                            self.graph[edge.to][edge.rev].cap += result
                            return result
                    it[v] += 1
                return 0
            while True:
                pushed = dfs(source, 10 ** 9)
                if pushed == 0:
                    break
                flow += pushed
        return flow

def solve_strict_layer_date_assignment(candidates, sample_keys, quotas):
    required_cols = {'sample_key', UNIQUE_ID_COL, 'candidate_dt', 'rps_layer'}
    missing = sorted(required_cols - set(candidates.columns))
    if missing:
        raise KeyError(f'候选表缺少字段：{missing}')
    sample_keys = list(sample_keys)
    quotas = {layer: int(quotas.get(layer, 0)) for layer in ['L', 'M', 'H']}
    if sum(quotas.values()) != len(sample_keys):
        raise ValueError(f'层级配额和不等于样本数：quotas={quotas}, n={len(sample_keys)}')
    frame = candidates.copy()
    frame[UNIQUE_ID_COL] = frame[UNIQUE_ID_COL].apply(clean_id)
    frame['candidate_dt'] = pd.to_datetime(frame['candidate_dt'], errors='coerce').dt.normalize()
    frame['rps_layer'] = frame['rps_layer'].astype(str).str.upper().str.strip()
    frame = frame[frame['sample_key'].isin(sample_keys) & frame['candidate_dt'].notna() & frame['rps_layer'].isin(['L', 'M', 'H'])].copy()
    if 'selection_cost' not in frame.columns:
        frame['selection_cost'] = 0.0
    frame['selection_cost'] = pd.to_numeric(frame['selection_cost'], errors='coerce').fillna(np.inf)
    frame = frame.sort_values(['sample_key', 'selection_cost', 'candidate_dt', 'rps_layer'], kind='mergesort').drop_duplicates(['sample_key', UNIQUE_ID_COL, 'candidate_dt'], keep='first')
    frame = frame.reset_index(drop=True)
    frame['_candidate_row_id'] = np.arange(len(frame), dtype=int)
    date_keys = list(dict.fromkeys(zip(frame[UNIQUE_ID_COL], frame['candidate_dt'])))
    sample_node = {key: idx + 1 for (idx, key) in enumerate(sample_keys)}
    next_node = 1 + len(sample_node)
    date_node = {key: next_node + idx for (idx, key) in enumerate(date_keys)}
    next_node += len(date_node)
    layer_node = {layer: next_node + idx for (idx, layer) in enumerate(['L', 'M', 'H'])}
    source = 0
    sink = next_node + len(layer_node)
    dinic = _Dinic(sink + 1)
    for key in sample_keys:
        dinic.add_edge(source, sample_node[key], 1)
    for (_, row) in frame.iterrows():
        key = row['sample_key']
        date_key = (row[UNIQUE_ID_COL], row['candidate_dt'])
        dinic.add_edge(sample_node[key], date_node[date_key], 1, meta={'candidate_row_id': int(row['_candidate_row_id']), 'kind': 'sample_date'})
    date_layer = frame.groupby([UNIQUE_ID_COL, 'candidate_dt'], sort=False)['rps_layer'].agg(lambda s: sorted(set(s))[0]).to_dict()
    for (key, node) in date_node.items():
        dinic.add_edge(node, layer_node[date_layer[key]], 1)
    for (layer, node) in layer_node.items():
        dinic.add_edge(node, sink, quotas[layer])
    flow = dinic.max_flow(source, sink)
    if flow != len(sample_keys):
        availability = frame.groupby('rps_layer')['sample_key'].nunique().reindex(['L', 'M', 'H'], fill_value=0).to_dict()
        missing_samples = sorted(set(sample_keys) - set(frame['sample_key']))[:20]
        raise ValueError(f'严格配额不可实现：max_flow={flow}/{len(sample_keys)}, quotas={quotas}, layer_available_sample_count={availability}, samples_without_candidate={missing_samples}')
    selected_ids = []
    for key in sample_keys:
        node = sample_node[key]
        used = [edge.meta['candidate_row_id'] for edge in dinic.graph[node] if edge.meta and edge.meta.get('kind') == 'sample_date' and (edge.original_cap == 1) and (edge.cap == 0)]
        if len(used) != 1:
            raise RuntimeError(f'样本{key}的流分配数量异常：{used}')
        selected_ids.append(used[0])
    selected = frame.set_index('_candidate_row_id').loc[selected_ids].reset_index(drop=True)
    actual = selected['rps_layer'].value_counts().reindex(['L', 'M', 'H'], fill_value=0).astype(int).to_dict()
    if actual != quotas:
        raise RuntimeError(f'严格配额结果不一致：expected={quotas}, actual={actual}')
    if selected.duplicated([UNIQUE_ID_COL, 'candidate_dt']).any():
        raise RuntimeError('严格配额结果存在重复grid-date。')
    if set(selected['sample_key']) != set(sample_keys):
        raise RuntimeError('严格配额结果未覆盖全部正样本。')
    return selected

def _process_window_mask(dates):
    start = pd.Timestamp(config.EXCLUDED_PROCESS_START)
    end = pd.Timestamp(config.EXCLUDED_PROCESS_END)
    parsed = pd.to_datetime(dates, errors='coerce')
    return (parsed >= start) & (parsed <= end)

def load_master_positive_mask(path):
    global known_positive_times_by_grid
    frame = read_table_robust(path, name='完整906正样本清单', required_cols=[UNIQUE_ID_COL, SLIDE_TIME_COL])
    frame = standardize_positive_sample_df(frame, 'Master906')
    known_positive_times_by_grid = frame.groupby(UNIQUE_ID_COL)[SLIDE_TIME_COL].apply(lambda s: sorted(set(pd.to_datetime(s).dt.normalize()))).to_dict()
    return frame

def _candidate_dates_for_grid(gid, known_times):
    known_times = normalize_time_list(known_times)
    known_set = set(known_times)
    start = pd.Timestamp(config.EXCLUDED_PROCESS_START)
    end = pd.Timestamp(config.EXCLUDED_PROCESS_END)
    for cand_dt in valid_rain_dates:
        cand_dt = pd.Timestamp(cand_dt).normalize()
        if not START_YEAR <= cand_dt.year <= END_YEAR:
            continue
        if config.RPS_USE_FLOOD_SEASON_ONLY and cand_dt.month not in FLOOD_SEASON_MONTHS:
            continue
        if start <= cand_dt <= end:
            continue
        if cand_dt in known_set:
            continue
        if known_times:
            min_gap = min((abs((cand_dt - dt).days) for dt in known_times))
            if min_gap <= config.SAFE_DAY_WINDOW:
                continue
        else:
            min_gap = np.nan
        yield (cand_dt, min_gap)

def learn_or_load_stage_a_thresholds(train_pos, master_positive, frozen_path, force=False):
    frozen_path = Path(frozen_path)
    train_hash = sha256_file(config.TRAIN_POS_CSV)
    master_hash = sha256_file(config.MASTER_POSITIVE_CSV)
    expected_meta = {'train_positive_sha256': train_hash, 'master_positive_sha256': master_hash, 'rps_low_q': float(config.RPS_LOW_Q), 'rps_mid_q': float(config.RPS_MID_Q), 'rps_high_q': float(config.RPS_HIGH_Q), 'rain_window': config.RAIN_WINDOW_NAME, 'excluded_process_start': config.EXCLUDED_PROCESS_START, 'excluded_process_end': config.EXCLUDED_PROCESS_END}
    if frozen_path.exists() and (not force):
        saved = pd.read_csv(frozen_path, encoding='utf-8-sig').iloc[0].to_dict()
        for (key, expected) in expected_meta.items():
            actual = saved.get(key)
            if isinstance(expected, float):
                if not np.isclose(float(actual), expected):
                    raise ValueError(f'冻结阈值元数据不匹配：{key}, expected={expected}, actual={actual}')
            elif str(actual) != str(expected):
                raise ValueError(f'冻结阈值元数据不匹配：{key}, expected={expected}, actual={actual}')
        thresholds = validate_stage_a_threshold_separation({'q40': saved['train_frozen_q40_mm'], 'q75': saved['train_frozen_q75_mm'], 'q90': saved['train_frozen_q90_mm']})
        print(f'使用已冻结的降雨阈值：{frozen_path}')
        return thresholds
    values = []
    train_grids = sorted(set(train_pos[UNIQUE_ID_COL].apply(clean_id)))
    for (idx, gid) in enumerate(train_grids, start=1):
        known_times = known_positive_times_by_grid.get(gid, [])
        for (cand_dt, _) in _candidate_dates_for_grid(gid, known_times):
            rain_sum = float(np.sum(extract_rain_features(gid, cand_dt)))
            if np.isfinite(rain_sum):
                values.append(rain_sum)
        if idx % 50 == 0:
            print(f'   降雨阈值扫描：{idx}/{len(train_grids)} | values={len(values)}')
            save_rain_value_cache(force=False)
    if not values:
        raise ValueError('Train候选池没有有效降雨值，无法学习阶段A共同阈值。')
    series = pd.Series(values, dtype=float)
    if int(series.nunique(dropna=True)) < 10:
        raise ValueError(f'Train候选降雨唯一值过少：{series.nunique(dropna=True)}，疑似降雨提取异常。')
    thresholds = validate_stage_a_threshold_separation({'q40': series.quantile(config.RPS_LOW_Q), 'q75': series.quantile(config.RPS_MID_Q), 'q90': series.quantile(config.RPS_HIGH_Q)})
    row = {**expected_meta, 'candidate_value_count': int(len(series)), 'train_unique_grid_count': int(len(train_grids)), 'train_frozen_q40_mm': thresholds['q40'], 'train_frozen_q75_mm': thresholds['q75'], 'train_frozen_q90_mm': thresholds['q90'], 'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(frozen_path, index=False, encoding='utf-8-sig')
    print(f'降雨阈值已保存：{frozen_path}')
    save_rain_value_cache(force=True)
    return thresholds

def validate_stage_a_threshold_separation(thresholds):
    thresholds = validate_rps_thresholds(thresholds)
    (q40, q75, q90) = (thresholds['q40'], thresholds['q75'], thresholds['q90'])
    if not q40 < q75 < q90:
        raise ValueError(f'阶段A要求Q40<Q75<Q90以形成非空L/M/H层，实际q40={q40}, q75={q75}, q90={q90}。')
    if q90 <= 0:
        raise ValueError('阶段A Q90<=0，疑似降雨提取失败。')
    return thresholds

def build_grid_candidate_pool(gid, thresholds):
    (q40, q75, q90) = (thresholds['q40'], thresholds['q75'], thresholds['q90'])
    rows = []
    known_times = known_positive_times_by_grid.get(gid, [])
    for (cand_dt, min_gap) in _candidate_dates_for_grid(gid, known_times):
        rain_sum = float(np.sum(extract_rain_features(gid, cand_dt)))
        layer = classify_rps_layer(rain_sum, q40, q75, q90)
        if layer not in {'L', 'M', 'H'}:
            continue
        rows.append({UNIQUE_ID_COL: gid, 'candidate_dt': cand_dt, 'candidate_rain_sum': rain_sum, 'rps_layer': layer, 'min_gap_to_any_slide_same_grid': min_gap, 'rps_q40': q40, 'rps_q75': q75, 'rps_q90': q90})
    return pd.DataFrame(rows)

def build_stage_a_candidate_edges(pos_samples, thresholds):
    pool_by_grid = {}
    edge_rows = []
    feasibility_rows = []
    layer_target = {'L': thresholds['q40'] / 2.0, 'M': (thresholds['q40'] + thresholds['q75']) / 2.0, 'H': (thresholds['q75'] + thresholds['q90']) / 2.0}
    for gid in sorted(pos_samples[UNIQUE_ID_COL].unique()):
        pool_by_grid[gid] = build_grid_candidate_pool(gid, thresholds)
    for (sample_key, row) in pos_samples.reset_index(drop=True).iterrows():
        gid = row[UNIQUE_ID_COL]
        slide_dt = pd.Timestamp(row[SLIDE_TIME_COL]).normalize()
        pool = pool_by_grid.get(gid, pd.DataFrame()).copy()
        counts = pool['rps_layer'].value_counts().reindex(['L', 'M', 'H'], fill_value=0).astype(int)
        feasibility_rows.append({'sample_key': int(sample_key), UNIQUE_ID_COL: gid, 'slide_dt': slide_dt, 'candidate_L_count': int(counts['L']), 'candidate_M_count': int(counts['M']), 'candidate_H_count': int(counts['H'])})
        for layer in ['L', 'M', 'H']:
            sub = pool[pool['rps_layer'] == layer].copy()
            if sub.empty:
                continue
            sub['day_gap'] = (sub['candidate_dt'] - slide_dt).abs().dt.days
            sub['selection_cost'] = (sub['candidate_rain_sum'] - layer_target[layer]).abs() - pd.to_numeric(sub['min_gap_to_any_slide_same_grid'], errors='coerce').fillna(0) * 1e-07
            sub = sub.sort_values(['selection_cost', 'min_gap_to_any_slide_same_grid', 'candidate_dt'], ascending=[True, False, True], kind='mergesort').head(int(config.MAX_CANDIDATES_PER_SAMPLE_LAYER))
            sub['sample_key'] = int(sample_key)
            sub['slide_dt'] = slide_dt
            edge_rows.append(sub)
    edges = pd.concat(edge_rows, ignore_index=True) if edge_rows else pd.DataFrame()
    feasibility = pd.DataFrame(feasibility_rows)
    return (edges, feasibility)

def build_train_dataset_strict_quota(pos_df, all_grids_gdf, fixed_type2_df, thresholds):
    pos_df = standardize_positive_sample_df(pos_df, 'Train')
    coords = all_grids_gdf[[UNIQUE_ID_COL, LONGITUDE_COL, LATITUDE_COL]].copy()
    coords[UNIQUE_ID_COL] = coords[UNIQUE_ID_COL].apply(clean_id)
    if LONGITUDE_COL not in pos_df.columns or LATITUDE_COL not in pos_df.columns:
        pos_df = pos_df.merge(coords, on=UNIQUE_ID_COL, how='left', validate='many_to_one')
    elif pos_df[[LONGITUDE_COL, LATITUDE_COL]].isna().any().any():
        pos_df = pos_df.drop(columns=[LONGITUDE_COL, LATITUDE_COL], errors='ignore').merge(coords, on=UNIQUE_ID_COL, how='left', validate='many_to_one')
    if pos_df[[LONGITUDE_COL, LATITUDE_COL]].isna().any().any():
        raise ValueError('Train正样本存在无法匹配网格坐标的记录。')
    pos_samples = pos_df[[UNIQUE_ID_COL, SLIDE_TIME_COL, LONGITUDE_COL, LATITUDE_COL]].copy().reset_index(drop=True)
    pos_samples['样本类型'] = '正样本'
    pos_samples['负样本类别'] = ''
    pos_samples['dataset'] = 'Train'
    pos_samples[SLIDE_LABEL_COL] = 1
    pos_samples['sample_weight'] = float(config.POS_SAMPLE_WEIGHT)
    n_pos = len(pos_samples)
    quotas = allocate_layer_quotas(n_pos, {'L': config.RPS_RATIO_LOW, 'M': config.RPS_RATIO_MID, 'H': config.RPS_RATIO_HIGH})
    (candidates, feasibility) = build_stage_a_candidate_edges(pos_samples, thresholds)
    selected = solve_strict_layer_date_assignment(candidates, list(range(n_pos)), quotas)
    type1_rows = []
    detail_rows = []
    for (_, chosen) in selected.iterrows():
        sample = pos_samples.iloc[int(chosen['sample_key'])]
        layer = str(chosen['rps_layer'])
        type1_rows.append({UNIQUE_ID_COL: sample[UNIQUE_ID_COL], SLIDE_TIME_COL: pd.Timestamp(chosen['candidate_dt']).normalize(), LONGITUDE_COL: sample[LONGITUDE_COL], LATITUDE_COL: sample[LATITUDE_COL], '样本类型': '负样本', '负样本类别': config.TYPE1_NEG_TYPE, 'dataset': 'Train', SLIDE_LABEL_COL: 0, 'sample_weight': get_type1_sample_weight(layer)})
        detail_rows.append({'dataset': 'Train', 'sample_key': int(chosen['sample_key']), UNIQUE_ID_COL: sample[UNIQUE_ID_COL], 'slide_dt': pd.Timestamp(sample[SLIDE_TIME_COL]).normalize(), 'selected_dt': pd.Timestamp(chosen['candidate_dt']).normalize(), 'selection_source': f'strict_quota_{layer}', 'rps_target_layer': layer, 'rps_selected_layer': layer, 'rps_layer_reason': 'strict_global_flow_no_fallback', 'day_gap': int(chosen.get('day_gap', 0)), 'candidate_rain_sum': float(chosen['candidate_rain_sum']), 'sample_weight': get_type1_sample_weight(layer), 'rps_q40': float(chosen['rps_q40']), 'rps_q75': float(chosen['rps_q75']), 'rps_q90': float(chosen['rps_q90']), 'min_gap_to_any_slide_same_grid': chosen.get('min_gap_to_any_slide_same_grid', np.nan), 'selection_cost': chosen.get('selection_cost', np.nan), 'note': 'strict_exact_layer_quota_and_unique_grid_date'})
    neg_type1 = pd.DataFrame(type1_rows)
    detail = pd.DataFrame(detail_rows)
    known_pairs = {(gid, pd.Timestamp(dt).normalize()) for (gid, dates) in known_positive_times_by_grid.items() for dt in dates}
    selected_pairs = set(zip(neg_type1[UNIQUE_ID_COL], pd.to_datetime(neg_type1[SLIDE_TIME_COL]).dt.normalize()))
    conflicts = selected_pairs & known_pairs
    if conflicts:
        raise ValueError(f'Type1与完整正样本grid-date冲突，示例={list(conflicts)[:10]}')
    if _process_window_mask(neg_type1[SLIDE_TIME_COL]).any():
        raise ValueError('Type1包含2022年6月连续过程窗口日期。')
    if neg_type1.duplicated([UNIQUE_ID_COL, SLIDE_TIME_COL]).any():
        raise ValueError('Type1存在重复grid-date。')
    actual = detail['rps_selected_layer'].value_counts().reindex(['L', 'M', 'H'], fill_value=0).astype(int).to_dict()
    if actual != quotas:
        raise ValueError(f'Type1实际层级配额不一致：expected={quotas}, actual={actual}')
    neg_type2 = fixed_type2_df.copy().reset_index(drop=True)
    neg_type2[UNIQUE_ID_COL] = neg_type2[UNIQUE_ID_COL].apply(clean_id)
    neg_type2[SLIDE_TIME_COL] = pd.to_datetime(neg_type2[SLIDE_TIME_COL], errors='coerce').dt.normalize()
    neg_type2['样本类型'] = '负样本'
    neg_type2['负样本类别'] = config.TYPE2_NEG_TYPE
    neg_type2['dataset'] = 'Train'
    neg_type2[SLIDE_LABEL_COL] = 0
    neg_type2['sample_weight'] = float(config.TYPE2_SAMPLE_WEIGHT)
    assert_fixed_type2(neg_type2, n_pos, 'Train')
    final = pd.concat([pos_samples, neg_type1, neg_type2], ignore_index=True)
    assert_final_dataset_integrity(final, n_pos, 'Train')
    quota_audit = pd.DataFrame([{'experiment_tag': config.STAGE_A_TAG, 'positive_count': n_pos, 'type1_count': len(neg_type1), 'type2_count': len(neg_type2), 'target_L': quotas['L'], 'actual_L': actual['L'], 'target_M': quotas['M'], 'actual_M': actual['M'], 'target_H': quotas['H'], 'actual_H': actual['H'], 'fallback_count': 0, 'duplicate_type1_grid_date_count': int(neg_type1.duplicated([UNIQUE_ID_COL, SLIDE_TIME_COL]).sum()), 'known_positive_conflict_count': int(len(conflicts)), 'process_window_count': int(_process_window_mask(neg_type1[SLIDE_TIME_COL]).sum()), 'strict_quota_pass': bool(actual == quotas)}])
    return (final, detail, feasibility, quota_audit)

def _set_output_paths(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR = str(output_dir)
    config.TRAIN_CSV = str(output_dir / '训练集_正负样本_带静态特征.csv')
    config.ALL_CSV = str(output_dir / '正负样本_带静态特征.csv')
    config.ALL_XLSX = str(output_dir / '正负样本_带静态特征.xlsx')
    config.TRAIN_WITH_RAIN_CSV = str(output_dir / '训练集_正负样本_带静态特征_带降雨.csv')
    config.TRAIN_WITH_RAIN_XLSX = str(output_dir / '训练集_正负样本_带静态特征_带降雨.xlsx')
    config.TYPE1_DETAIL_CSV = str(output_dir / 'Type1选择明细.csv')
    config.TYPE1_SOURCE_SUMMARY_CSV = str(output_dir / 'Type1来源统计汇总.csv')
    config.TYPE1_LAYER_SUMMARY_CSV = str(output_dir / 'Type1_RPS分层统计汇总.csv')
    config.TYPE1_RAIN_SCAN_SUMMARY_CSV = str(output_dir / '降雨栅格扫描汇总.csv')
    config.FIXED_TYPE2_SUMMARY_CSV = str(output_dir / '固定Type2来源统计.csv')
    config.FIXED_TYPE2_BOUNDARY_AUDIT_CSV = str(output_dir / '固定Type2_统一边界过滤审计.csv')
    config.FIXED_TYPE2_SOURCE_SHA256_CSV = str(output_dir / '固定Type2_基准来源文件SHA256.csv')
    config.FIXED_TYPE2_KEY_SHA256_CSV = str(output_dir / '固定Type2_KeySHA256审计.csv')
    config.TRAIN_RPS_THRESHOLD_CSV = str(output_dir / '训练集_RPS降雨分层冻结阈值.csv')
    config.TRAIN_RULE_SUMMARY_CSV = str(output_dir / '训练集_Type1规则汇总.csv')
    config.GRID_RAIN_THRESHOLD_CSV = str(output_dir / '训练集_网格正样本事件数统计.csv')
    config.RAIN_VALUE_CACHE_PKL = str(output_dir / '_cache_rain_value_by_grid_date.pkl')
    config.CHECKPOINT_DIR = str(output_dir / '_checkpoints')
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

def parse_args():
    parser = argparse.ArgumentParser(description='第一类Type1统一采样：Train-only严格L/M/H配额')
    parser.add_argument('--output-dir', type=Path, default=None, help='当前实验结果目录；默认按tag自动创建。')
    parser.add_argument('--tag', default=config.STAGE_A_TAG)
    parser.add_argument('--ratio-low', type=float, default=config.RPS_RATIO_LOW)
    parser.add_argument('--ratio-mid', type=float, default=config.RPS_RATIO_MID)
    parser.add_argument('--ratio-high', type=float, default=config.RPS_RATIO_HIGH)
    parser.add_argument('--frozen-threshold-path', type=Path, default=config.STAGE_A_DIR / '实验结果' / '共享冻结阈值' / '阶段A_Train冻结RPS阈值.csv', help='训练集降雨分层阈值文件，不存在时计算并保存。')
    parser.add_argument('--force-relearn-threshold', action='store_true')
    parser.add_argument('--train-positive', type=Path, default=Path(config.TRAIN_POS_CSV))
    parser.add_argument('--master-positive', type=Path, default=Path(config.MASTER_POSITIVE_CSV))
    parser.add_argument('--baseline-train', type=Path, default=Path(config.BASELINE_TRAIN_FINAL_CSV))
    parser.add_argument('--grid-shp', type=Path, default=Path(config.SANMING_GRID_SHP))
    parser.add_argument('--static-table', type=Path, default=Path(config.STATIC_FEATURES_XLSX))
    parser.add_argument('--rain-dir', type=Path, default=Path(config.RAIN_TIF_DIR))
    parser.add_argument('--rain-cache-path', type=Path, default=config.STAGE_A_DIR / '实验结果' / '共享冻结阈值' / '_cache_rain_value_by_grid_date.pkl', help='网格日期降雨缓存文件。')
    parser.add_argument('--disable-resume', action='store_true')
    return parser.parse_args()

def main():
    args = parse_args()
    config.RPS_RATIO_LOW = float(args.ratio_low)
    config.RPS_RATIO_MID = float(args.ratio_mid)
    config.RPS_RATIO_HIGH = float(args.ratio_high)
    ratio_sum = config.RPS_RATIO_LOW + config.RPS_RATIO_MID + config.RPS_RATIO_HIGH
    if any((x < 0 for x in (config.RPS_RATIO_LOW, config.RPS_RATIO_MID, config.RPS_RATIO_HIGH))):
        raise ValueError('L/M/H比例不能为负数。')
    if abs(ratio_sum - 1.0) > 1e-12:
        raise ValueError(f'L/M/H比例之和必须为1，当前={ratio_sum:.12f}')
    config.STAGE_A_TAG = validate_or_generate_experiment_tag(args.tag, config.RPS_RATIO_LOW, config.RPS_RATIO_MID, config.RPS_RATIO_HIGH)
    config.TYPE1_WEIGHT_L = 1.0
    config.TYPE1_WEIGHT_M = 1.0
    config.TYPE1_WEIGHT_H = 1.0
    config.RPS_ALLOW_LAYER_FALLBACK = False
    config.TRAIN_POS_CSV = str(args.train_positive)
    config.MASTER_POSITIVE_CSV = str(args.master_positive)
    config.BASELINE_TRAIN_FINAL_CSV = str(args.baseline_train)
    config.SANMING_GRID_SHP = str(args.grid_shp)
    config.STATIC_FEATURES_XLSX = str(args.static_table)
    config.RAIN_TIF_DIR = str(args.rain_dir)
    config.FROZEN_THRESHOLD_PATH = str(args.frozen_threshold_path)
    config.ENABLE_RESUME = not bool(args.disable_resume)
    config.TYPE1_NEG_TYPE = f'Type1_SameGrid_StageA_{config.STAGE_A_TAG}'
    config.ABLATION_TYPE = f'StageA_{config.STAGE_A_TAG} + FixedBaselineTrainType2'
    output_dir = Path(args.output_dir) if args.output_dir is not None else config.STAGE_A_DIR / '实验结果' / f'{config.STAGE_A_TAG}_Q40_75_90_SW30' / '实验结果'
    _set_output_paths(output_dir)
    if args.rain_cache_path is not None:
        config.RAIN_VALUE_CACHE_PKL = str(args.rain_cache_path)
        Path(config.RAIN_VALUE_CACHE_PKL).parent.mkdir(parents=True, exist_ok=True)
    print('🚀 第一类Type1统一采样：Train-only严格配额')
    print(f'   实验={config.STAGE_A_TAG}')
    print(f'   输出目录={output_dir}')
    print(f'   基准Train={config.BASELINE_TRAIN_FINAL_CSV}')
    print(f'   L/M/H={config.RPS_RATIO_LOW:.2f}/{config.RPS_RATIO_MID:.2f}/{config.RPS_RATIO_HIGH:.2f}')
    print('   Baseline只读复用；固定公共Val/Test不在本脚本中重建。')
    print('   层级回退=禁止；实际配额必须精确达到设计值。')
    grid_gdf = gpd.read_file(config.SANMING_GRID_SHP, encoding=config.SHP_ENCODING)
    if UNIQUE_ID_COL not in grid_gdf.columns and 'grid_id' in grid_gdf.columns:
        grid_gdf = grid_gdf.rename(columns={'grid_id': UNIQUE_ID_COL})
    if UNIQUE_ID_COL not in grid_gdf.columns:
        raise KeyError(f'网格SHP缺少{UNIQUE_ID_COL}')
    grid_gdf[UNIQUE_ID_COL] = grid_gdf[UNIQUE_ID_COL].apply(clean_id)
    projected = grid_gdf.to_crs(epsg=4547)
    centroids = projected.geometry.centroid.to_crs(epsg=4326)
    grid_gdf[LONGITUDE_COL] = centroids.x.to_numpy(dtype=float)
    grid_gdf[LATITUDE_COL] = centroids.y.to_numpy(dtype=float)
    build_grid_centroid(grid_gdf)
    static_df = read_table_robust(config.STATIC_FEATURES_XLSX, '静态特征表', required_cols=[UNIQUE_ID_COL])
    static_df[UNIQUE_ID_COL] = static_df[UNIQUE_ID_COL].apply(clean_id)
    init_rain_data()
    if not valid_rain_dates:
        raise ValueError('没有有效降雨TIF，禁止继续。')
    train_pos = read_table_robust(config.TRAIN_POS_CSV, 'Train正样本', required_cols=[UNIQUE_ID_COL, SLIDE_TIME_COL])
    train_pos = standardize_positive_sample_df(train_pos, 'Train')
    master_positive = load_master_positive_mask(config.MASTER_POSITIVE_CSV)
    thresholds = learn_or_load_stage_a_thresholds(train_pos, master_positive, config.FROZEN_THRESHOLD_PATH, force=bool(args.force_relearn_threshold))
    fixed_type2 = load_fixed_type2_from_baseline(config.BASELINE_TRAIN_FINAL_CSV, 'Train')
    fixed_type2[UNIQUE_ID_COL] = fixed_type2[UNIQUE_ID_COL].apply(clean_id)
    fixed_type2[SLIDE_TIME_COL] = pd.to_datetime(fixed_type2[SLIDE_TIME_COL], errors='coerce').dt.normalize()
    if fixed_type2[SLIDE_TIME_COL].isna().any():
        raise ValueError('固定Train Type2存在无法解析的日期。')
    if _process_window_mask(fixed_type2[SLIDE_TIME_COL]).any():
        raise ValueError('固定Train Type2包含2022年6月连续过程窗口日期。')
    master_pairs = {(gid, pd.Timestamp(dt).normalize()) for (gid, dates) in known_positive_times_by_grid.items() for dt in dates}
    fixed_type2_pairs = set(zip(fixed_type2[UNIQUE_ID_COL], fixed_type2[SLIDE_TIME_COL]))
    fixed_type2_conflicts = fixed_type2_pairs & master_pairs
    if fixed_type2_conflicts:
        raise ValueError(f'固定Train Type2与完整正样本grid-date冲突：{list(fixed_type2_conflicts)[:10]}')
    boundary_audit = validate_fixed_type2_boundary(fixed_type2, 'Train', config.BASELINE_TRAIN_FINAL_CSV)
    baseline_source_sha256 = sha256_file(config.BASELINE_TRAIN_FINAL_CSV)
    type2_key_sha256 = fixed_type2_key_sha256(fixed_type2)
    pd.DataFrame([{**boundary_audit, 'source_sha256': baseline_source_sha256, 'type2_key_sha256': type2_key_sha256}]).to_csv(config.FIXED_TYPE2_SUMMARY_CSV, index=False, encoding='utf-8-sig')
    pd.DataFrame([{'dataset': 'Train', 'type2_count': int(len(fixed_type2)), 'canonical_key_columns': 'unique_id|滑坡发生时间|负样本类别', 'type2_key_sha256': type2_key_sha256, 'baseline_train_path': str(Path(config.BASELINE_TRAIN_FINAL_CSV).resolve()), 'baseline_train_sha256': baseline_source_sha256}]).to_csv(config.FIXED_TYPE2_KEY_SHA256_CSV, index=False, encoding='utf-8-sig')
    (train_raw, detail, feasibility, quota_audit) = build_train_dataset_strict_quota(train_pos, grid_gdf, fixed_type2, thresholds)
    detail.to_csv(config.TYPE1_DETAIL_CSV, index=False, encoding='utf-8-sig')
    feasibility.to_csv(Path(config.OUTPUT_DIR) / '阶段A_Type1候选可行性审计.csv', index=False, encoding='utf-8-sig')
    quota_audit.to_csv(Path(config.OUTPUT_DIR) / '阶段A_Type1严格配额审计.csv', index=False, encoding='utf-8-sig')
    layer_summary = detail.groupby('rps_selected_layer', as_index=False).agg(count=('sample_key', 'size'), candidate_rain_mean=('candidate_rain_sum', 'mean'), candidate_rain_median=('candidate_rain_sum', 'median'))
    layer_summary['ratio'] = layer_summary['count'] / len(detail)
    layer_summary.to_csv(config.TYPE1_LAYER_SUMMARY_CSV, index=False, encoding='utf-8-sig')
    train_final = build_final_table_robust(train_raw, static_df, 'Train')
    assert_rain_columns_ready(train_final, 'Train最终样本')
    rain_values = train_final[config.RAIN_OUTPUT_COLS].apply(pd.to_numeric, errors='coerce')
    if int(rain_values.notna().sum().sum()) == 0:
        raise ValueError('Train的7日降雨全部为空，禁止写出。')
    if float(rain_values.fillna(0.0).abs().to_numpy().sum()) <= 0.0:
        raise ValueError('Train的7日降雨全部为0，疑似坐标或TIF采样失败，禁止写出。')
    if int(rain_values.nunique(dropna=True).sum()) <= len(config.RAIN_OUTPUT_COLS):
        raise ValueError('Train的7日降雨变化不足，疑似提取异常，禁止写出。')
    save_data(train_final, config.TRAIN_CSV)
    save_data(train_final, config.TRAIN_WITH_RAIN_CSV, config.TRAIN_WITH_RAIN_XLSX, 'Train带降雨')
    save_data(train_final, config.ALL_CSV, config.ALL_XLSX, 'Train-only兼容汇总')
    manifest = {'experiment_tag': config.STAGE_A_TAG, 'baseline_mode': 'reuse_read_only', 'public_evaluation_protocol': 'structured_only_external_to_sampler', 'project_root': str(config.PROJECT_ROOT), 'type1_root': str(config.TYPE1_ROOT), 'stage_a_dir': str(config.STAGE_A_DIR), 'train_only_type1_rebuild': True, 'rps_ratio_low': config.RPS_RATIO_LOW, 'rps_ratio_mid': config.RPS_RATIO_MID, 'rps_ratio_high': config.RPS_RATIO_HIGH, 'rps_low_q': config.RPS_LOW_Q, 'rps_mid_q': config.RPS_MID_Q, 'rps_high_q': config.RPS_HIGH_Q, 'safe_day_window': config.SAFE_DAY_WINDOW, 'pos_sample_weight': config.POS_SAMPLE_WEIGHT, 'type2_sample_weight': config.TYPE2_SAMPLE_WEIGHT, 'type1_weight_l': config.TYPE1_WEIGHT_L, 'type1_weight_m': config.TYPE1_WEIGHT_M, 'type1_weight_h': config.TYPE1_WEIGHT_H, 'fallback_allowed': False, 'max_candidates_per_sample_layer': int(config.MAX_CANDIDATES_PER_SAMPLE_LAYER), 'excluded_process_start': config.EXCLUDED_PROCESS_START, 'excluded_process_end': config.EXCLUDED_PROCESS_END, 'frozen_threshold_path': str(Path(config.FROZEN_THRESHOLD_PATH).resolve()), 'frozen_threshold_sha256': sha256_file(config.FROZEN_THRESHOLD_PATH), 'train_positive_sha256': sha256_file(config.TRAIN_POS_CSV), 'master_positive_sha256': sha256_file(config.MASTER_POSITIVE_CSV), 'fixed_train_type2_source_sha256': baseline_source_sha256, 'fixed_train_type2_key_sha256': type2_key_sha256, 'fixed_train_type2_key_columns': [UNIQUE_ID_COL, SLIDE_TIME_COL, '负样本类别'], 'output_train_sha256': sha256_file(config.TRAIN_WITH_RAIN_CSV), 'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    with open(Path(config.OUTPUT_DIR) / 'type1_experiment_manifest.json', 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    save_rain_value_cache(force=True)
    print('Type 1 样本构建完成。')
    print(quota_audit.to_string(index=False))
if __name__ == '__main__':
    main()
