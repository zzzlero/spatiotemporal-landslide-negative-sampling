from __future__ import annotations
import os
from pathlib import Path

import os
import hashlib
import json
import random
import warnings
import re
from itertools import combinations
from collections import deque
from datetime import timedelta
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from shapely.ops import unary_union
from pyproj import Transformer, CRS

class Config:
    BASE_SPLIT_DIR = os.environ.get('LANDSLIDE_SPLIT_DIR', str(Path(__file__).resolve().parent / 'inputs/splits'))
    TRAIN_POS_CSV = os.path.join(BASE_SPLIT_DIR, 'train.csv')
    VAL_POS_CSV = os.path.join(BASE_SPLIT_DIR, 'val.csv')
    TEST_POS_CSV = os.path.join(BASE_SPLIT_DIR, 'test.csv')
    SANMING_GRID_SHP = os.environ.get('LANDSLIDE_GRID', str(Path(__file__).resolve().parent / 'inputs/grid.shp'))
    STATIC_FEATURES_XLSX = os.environ.get('LANDSLIDE_STATIC', str(Path(__file__).resolve().parent / 'inputs/static.xlsx'))
    RAIN_TIF_DIR = os.environ.get('LANDSLIDE_RAIN_DIR', str(Path(__file__).resolve().parent / 'inputs/rain'))
    KG_DIR = os.environ.get('LANDSLIDE_KG_DIR', str(Path(__file__).resolve().parent / 'inputs/kg'))
    EDGE_TABLE = os.path.join(KG_DIR, 'grid_centric_landslide_kg_entity_only_edges.csv')
    ATTRLEVEL_STATS = os.path.join(KG_DIR, 'attribute_level_stats.csv')
    OUTPUT_DIR = os.environ.get('TYPE2_SUPPORT_OUTPUT_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '_support_output'))
    BASELINE_OUTPUT_DIR = os.environ.get('LANDSLIDE_BASELINE_DIR', str(Path(__file__).resolve().parent / 'project/01-基准实验正负样本-正样本加随机时间+缓冲区外随机采样/实验结果'))
    BASELINE_TRAIN_FINAL_CSV = os.path.join(BASELINE_OUTPUT_DIR, '训练集_正负样本_带静态特征.xlsx')
    BASELINE_VAL_FINAL_CSV = os.path.join(BASELINE_OUTPUT_DIR, '验证集_正负样本_带静态特征.xlsx')
    BASELINE_TEST_FINAL_CSV = os.path.join(BASELINE_OUTPUT_DIR, '测试集_正负样本_带静态特征.xlsx')
    TRAIN_CSV = os.path.join(OUTPUT_DIR, '训练集_正负样本_带静态特征.csv')
    VAL_CSV = os.path.join(OUTPUT_DIR, '验证集_正负样本_带静态特征.csv')
    TEST_CSV = os.path.join(OUTPUT_DIR, '测试集_正负样本_带静态特征.csv')
    ALL_CSV = os.path.join(OUTPUT_DIR, '正负样本_带静态特征.csv')
    ALL_XLSX = os.path.join(OUTPUT_DIR, '正负样本_带静态特征.xlsx')
    TRAIN_RULE_SUMMARY_CSV = os.path.join(OUTPUT_DIR, '训练集_Type1规则汇总.csv')
    GRID_RAIN_THRESHOLD_CSV = os.path.join(OUTPUT_DIR, '网格滑坡阈值_仅训练集统计.csv')
    TYPE1_DETAIL_CSV = os.path.join(OUTPUT_DIR, 'Type1选择明细.csv')
    TYPE1_SOURCE_SUMMARY_CSV = os.path.join(OUTPUT_DIR, 'Type1来源统计汇总.csv')
    TYPE1_RAIN_SCAN_SUMMARY_CSV = os.path.join(OUTPUT_DIR, '降雨栅格扫描汇总.csv')
    TYPE2_DEBUG_CSV = os.path.join(OUTPUT_DIR, 'Type2_中低相似带_Debug.csv')
    TYPE2_DIAG_CSV = os.path.join(OUTPUT_DIR, 'Type2_中低相似带_诊断.csv')
    TYPE2_POOL_CSV = os.path.join(OUTPUT_DIR, 'Type2_中低相似带_池统计.csv')
    TYPE2_THRESHOLD_JSON = os.path.join(OUTPUT_DIR, 'Type2_中低相似带_阈值与分配信息.json')
    TYPE2_CANDIDATE_POOL_CSV = os.path.join(OUTPUT_DIR, 'Type2_中低相似带_候选池.csv')
    TYPE2_COUNTER_PATH_COVERAGE_CSV = os.path.join(OUTPUT_DIR, 'Type2_KG反证路径覆盖统计.csv')
    TYPE2_CLUSTER_DIAG_CSV = os.path.join(OUTPUT_DIR, 'Type2_负样本聚集团诊断.csv')
    TYPE2_EXPLAIN_CSV = os.path.join(OUTPUT_DIR, 'Type2_样本级KG解释.csv')
    TYPE2_FULL_ENRICHED_POOL_TRAIN_CSV = os.path.join(OUTPUT_DIR, 'Type2_完整增强候选池_Train.csv')
    TYPE2_FULL_ENRICHED_POOL_VAL_CSV = os.path.join(OUTPUT_DIR, 'Type2_完整增强候选池_Val.csv')
    TYPE2_FULL_ENRICHED_POOL_TEST_CSV = os.path.join(OUTPUT_DIR, 'Type2_完整增强候选池_Test.csv')
    KG_ATTRIBUTE_FILTER_REPORT_CSV = os.path.join(OUTPUT_DIR, 'KG属性等级过滤诊断.csv')
    ENABLE_KG_ATTRIBUTE_SEMANTIC_FILTER = True
    PRINT_KG_ATTRIBUTE_FILTER_SUMMARY = True
    PRINT_KG_ATTRIBUTE_FILTER_TOP_N = 80
    KG_ENV_ATTRIBUTE_NAME_HINTS = ['TWI_等级', '平均高程_等级', '平均坡度_等级', '平均坡向_等级', '地貌类型', '距河流距离_等级', '河网密度_等级', '距道路距离_等级', '距断层距离_等级', '地质岩性一级分类', '年均降雨_等级', '年平均NDVI_等级', '土地利用类型', '植被类型', '土壤二级分类']
    KG_ATTRIBUTE_EXCLUDE_KEYWORDS = ['省', '市', '县', '区', '乡', '镇', '村', '街道', '行政', '行政区划', 'province', 'city', 'county', 'district', 'town', 'village', 'admin', '研究区', '福建', '三明', '子区域', '分区', '滑坡类型', '区域类型', 'cluster', 'cluster_id', 'stratum', 'landslide_type', 'unique_id', 'grid_id', '经度', '纬度', 'longitude', 'latitude', 'x坐标', 'y坐标', 'row', 'col', '行号', '列号', '行_', '列_', 'dataset', 'train', 'val', 'test', 'label', '有无滑坡', '样本类型', '负样本类别']
    TYPE2_BOUNDARY_FILTER_REPORT_CSV = os.path.join(OUTPUT_DIR, 'Type2_边界残片过滤统计.csv')
    ENABLE_TYPE2_BOUNDARY_FILTER = True
    MIN_IN_CITY_AREA_RATIO_FOR_TYPE2 = 0.5
    MIN_IN_CITY_AREA_M2_FOR_TYPE2 = None
    MIN_GRID_GEOMETRY_AREA_M2_FOR_TYPE2 = None
    UNIQUE_ID_COL = 'unique_id'
    TIME_COL = '滑坡发生时间'
    LABEL_COL = '有无滑坡'
    LONGITUDE_COL = '经度'
    LATITUDE_COL = '纬度'
    SAMPLE_ID_COL = 'sample_id'
    DATASET_COL = 'dataset'
    NEG_TYPE_COL = '负样本类别'
    STRATUM_COL = '子区域_滑坡类型'
    SHP_ENCODING = 'gbk'
    GLOBAL_EXCLUDE_BUFFER = 1000
    PROJECT_CRS = 'EPSG:32650'
    RING_INTERVALS = [(1000, 3000), (3000, 5000), (5000, 8000)]
    RING_LABELS = ['R1', 'R2', 'R3']
    FLOOD_SEASON_MONTHS = [4, 5, 6, 7, 8, 9]
    START_YEAR = 1998
    END_YEAR = 2024
    RATIO_SAME_GRID = 1
    RATIO_BUFFER_OUT = 2
    RAIN_FEATURE_DAYS = [0, 1, 2, 3, 4, 5, 6]
    SAFE_DAY_WINDOW = 30
    MIN_DAY_APART = 10
    MIN_RAIN_THRESHOLD = 0.1
    RAIN_SIMILARITY_THRESHOLD = 0.5
    POS_RAIN_RATIO_UPPER = 0.75
    RAIN_SUM_DIFF_THRESHOLD = 20
    RELAXED_RAIN_SIMILARITY_THRESHOLD = 0.6
    RELAXED_POS_RAIN_RATIO_UPPER = 1.0
    ATTR_TOPK = 3
    KG_RISK_LOW_Q = float(os.environ.get('S1_GATE_Q', '0.40'))
    KG_COUNTER_HIGH_Q = 0.7
    KG_EXPOSURE_LOW_Q = 0.4
    DEBUG_HEAD_N = 12
    ENABLE_KG_COUNTER_PATH_COVERAGE = False
    COUNTER_PATH_COVERAGE_ALPHA = 0.15
    COUNTER_PATH_REPEAT_BETA = 0.05
    MIN_COUNTER_PATHS_FOR_COVERAGE = 1
    ENABLE_TYPE2_CLUSTER_CONSTRAINT = False
    MAX_NEG_CLUSTER_SIZE_CANDIDATES = [4, 6, 8]
    ENABLE_LOCAL_DENSITY_CONSTRAINT = False
    LOCAL_DENSITY_RADIUS_M = 1500
    MAX_NEG_WITHIN_LOCAL_RADIUS = 3
    ENABLE_TYPE2_LOCAL_ANCHOR_COVERAGE = False
    TYPE2_MIN_LOCAL_ANCHOR_NEG = 1
    ENABLE_TYPE2_RELAXED_RN_COMPENSATION = False
    KG_RELAXED_RISK_Q = 0.45
    KG_RELAXED_COUNTER_Q = 0.6
    KG_RELAXED_EXPOSURE_Q = 0.55
    TYPE2_RELAXED_SAMPLE_WEIGHT = 0.8
    ALLOW_TYPE2_RANDOM_FILL_FROM_ALL_CANDIDATES = False
    TYPE2_RANDOM_FILL_SAMPLE_WEIGHT = 0.5
    SAMPLE_TEMP = 5.0
    SCORE_WEIGHT_R = 0.3
    SCORE_WEIGHT_C = 0.5
    SCORE_WEIGHT_N = 0.2
    GATE_RULE = 'GateR: risk_closure_norm_le_TrainQ40'
    SCORE_FORMULA = '0.30*(1-risk_closure_norm)+0.50*counter_evidence_norm+0.20*(1-neighbor_exposure_norm)'
    TYPE2_NEG_TYPE = 'S1_Q_SENSITIVITY'
    EXPERIMENT_GROUP = 'GateR_Q40_A6WeightSoftRank'
    ABLATION_TYPE = 'Type1_FixedFromBaseline + S1_Q_SENSITIVITY'
    TYPE2_SELECTION_MODE = 'S1_GLOBAL_TOPK'
    TYPE2_CANDIDATE_SCOPE = 'global_safe_pool_hash_partitioned'
    SEMANTIC_MISSING_RISK = '__NO_RISK_PATH__'
    SEMANTIC_MISSING_COUNTER = '__NO_COUNTER_PATH__'
    ENABLE_GATER_HARD_GATE = True
    TYPE2_RANKING_MODE = 'W3_TOPK'
    S1_WEIGHT_MODE = 'BASE'
    _BASE_W_R = float(os.environ.get('S1_W_R', '0.30'))
    _BASE_W_C = float(os.environ.get('S1_W_C', '0.50'))
    _BASE_W_N = float(os.environ.get('S1_W_N', '0.20'))
    if S1_WEIGHT_MODE == 'NO_R':
        _den = _BASE_W_C + _BASE_W_N
        (GATER_WEIGHT_R, GATER_WEIGHT_C, GATER_WEIGHT_N) = (0.0, _BASE_W_C / _den, _BASE_W_N / _den)
    elif S1_WEIGHT_MODE == 'NO_C':
        _den = _BASE_W_R + _BASE_W_N
        (GATER_WEIGHT_R, GATER_WEIGHT_C, GATER_WEIGHT_N) = (_BASE_W_R / _den, 0.0, _BASE_W_N / _den)
    elif S1_WEIGHT_MODE == 'NO_RC':
        (GATER_WEIGHT_R, GATER_WEIGHT_C, GATER_WEIGHT_N) = (0.0, 0.0, 1.0)
    else:
        (GATER_WEIGHT_R, GATER_WEIGHT_C, GATER_WEIGHT_N) = (_BASE_W_R, _BASE_W_C, _BASE_W_N)
    GATER_GATE_RULE = f'GateR: risk_closure_norm_le_TrainQ{int(KG_RISK_LOW_Q * 100):02d}' if ENABLE_GATER_HARD_GATE else 'NoGate: global_safe_pool'
    GATER_SCORE_FORMULA = 'wr*(1-R)+wc*C+wn*(1-N)'
    GATE_RULE = GATER_GATE_RULE
config = Config()
UNIQUE_ID_COL = config.UNIQUE_ID_COL
LONGITUDE_COL = config.LONGITUDE_COL
LATITUDE_COL = config.LATITUDE_COL

def clean_id(x):
    if pd.isna(x):
        return ''
    text = str(x).replace('\ufeff', '').replace('ï»¿', '').strip()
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

def read_csv_robust(csv_path, name='表格文件', required_cols=None):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'{name} 不存在：{csv_path}')
    suffix = os.path.splitext(str(csv_path))[1].lower()
    if suffix in ['.xlsx', '.xls']:
        try:
            if suffix == '.xlsx':
                df = pd.read_excel(csv_path, engine='openpyxl')
            else:
                df = pd.read_excel(csv_path)
            df.columns = [str(c).replace('\ufeff', '').replace('ï»¿', '').strip() for c in df.columns]
            if required_cols is not None:
                missing = [c for c in required_cols if c not in df.columns]
                if missing:
                    print(f'⚠️ {name} Excel读取成功，但缺少字段：{missing}；当前字段：{list(df.columns)}')
                else:
                    print(f'✅ {name} Excel读取成功：行数={len(df)}，列数={len(df.columns)}')
            else:
                print(f'✅ {name} Excel读取成功：行数={len(df)}，列数={len(df.columns)}')
            return filter_positive_split_table_if_needed(df, name if 'name' in locals() else required_name if 'required_name' in locals() else '表格文件')
        except Exception as e:
            raise RuntimeError(f'{name} Excel读取失败：{csv_path}；错误：{repr(e)}')
    if suffix != '.csv':
        raise ValueError(f'{name} 文件格式不支持：{csv_path}；当前函数仅支持 .csv / .xlsx / .xls。')
    encodings = ['utf-8-sig', 'utf-8', 'gb18030', 'gbk', 'cp936', 'latin1']
    last_error = None
    for enc in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=enc, encoding_errors='strict', low_memory=False)
            df.columns = [str(c).replace('\ufeff', '').replace('ï»¿', '').strip() for c in df.columns]
            if required_cols is not None:
                missing = [c for c in required_cols if c not in df.columns]
                if missing:
                    print(f'⚠️ {name} 使用编码 {enc} 读取成功，但缺少字段：{missing}；当前字段：{list(df.columns)}')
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
    raise RuntimeError(f'{name} 尝试多种编码仍读取失败：{csv_path}\n已尝试编码：{encodings}\n最后错误：{repr(last_error)}\n建议：确认文件不是 xlsx 被误命名为 csv，或另存为 CSV UTF-8。')

def safe_quantile(s, q, default=0.0):
    s = pd.to_numeric(pd.Series(s), errors='coerce').dropna()
    if len(s) == 0:
        return default
    return float(s.quantile(q))

def ensure_projected_centroids(grid_gdf, project_crs):
    gdf = grid_gdf.copy()
    if gdf.crs is None:
        raise ValueError('网格 shp 缺少 CRS 信息，无法投影到米制坐标系。请先确认 SANMING_GRID_SHP 的坐标系，或在读取后手动设置 grid_gdf.crs。')
    if UNIQUE_ID_COL not in gdf.columns:
        raise KeyError(f'网格数据缺少唯一编号列：{UNIQUE_ID_COL}')
    gdf[UNIQUE_ID_COL] = gdf[UNIQUE_ID_COL].apply(clean_id)
    gdf_proj = gdf.to_crs(project_crs).copy()
    cent_proj = gdf_proj.geometry.centroid
    gdf_proj['x_m'] = cent_proj.x
    gdf_proj['y_m'] = cent_proj.y
    if LONGITUDE_COL not in gdf_proj.columns or LATITUDE_COL not in gdf_proj.columns:
        gdf_wgs84 = gdf_proj.to_crs(epsg=4326)
        cent_wgs84 = gdf_wgs84.geometry.centroid
        gdf_proj[LONGITUDE_COL] = cent_wgs84.x
        gdf_proj[LATITUDE_COL] = cent_wgs84.y
    return gdf_proj

def prepare_grid_lookup(grid_proj_gdf):
    need_cols = [UNIQUE_ID_COL, LONGITUDE_COL, LATITUDE_COL, 'x_m', 'y_m']
    missing = [c for c in need_cols if c not in grid_proj_gdf.columns]
    if missing:
        raise KeyError(f'grid_proj_gdf 缺少必要列：{missing}')
    lookup = grid_proj_gdf.copy()
    lookup[UNIQUE_ID_COL] = lookup[UNIQUE_ID_COL].apply(clean_id)
    lookup = lookup.drop_duplicates(subset=[UNIQUE_ID_COL]).reset_index(drop=True)
    lookup = lookup.set_index(UNIQUE_ID_COL, drop=False)
    return lookup

def find_existing_column(df, candidates):
    cols = list(df.columns)
    norm_map = {re.sub('\\s+', '', str(c).strip()).lower(): c for c in cols}
    for c in candidates:
        if c in cols:
            return c
        key = re.sub('\\s+', '', str(c).strip()).lower()
        if key in norm_map:
            return norm_map[key]
    return None

def resolve_boundary_area_metrics(gdf):
    out = gdf.copy()
    geometry_area = pd.Series(out.geometry.area, index=out.index, dtype='float64')
    geometry_area = pd.to_numeric(geometry_area, errors='coerce').replace([np.inf, -np.inf], np.nan)
    ratio_candidates = ['in_city_area_ratio', 'in_city_ratio', 'city_area_ratio', 'valid_area_ratio', 'area_ratio', 'clip_area_ratio', '市内面积占比', '市界内面积占比', '有效面积占比', '裁剪面积占比']
    in_city_area_candidates = ['in_city_area_m2', 'clip_area_m2', 'clipped_area_m2', 'valid_area_m2', '市内面积_m2', '市界内面积_m2', '有效面积_m2', '裁剪面积_m2']
    grid_area_candidates = ['grid_area_m2', 'full_grid_area_m2', 'orig_area_m2', 'original_area_m2', '网格面积_m2', '原始网格面积_m2', '完整网格面积_m2']
    ratio_col = find_existing_column(out, ratio_candidates)
    in_area_col = find_existing_column(out, in_city_area_candidates)
    grid_area_col = find_existing_column(out, grid_area_candidates)
    ratio = pd.Series(np.nan, index=out.index, dtype='float64')
    ratio_source = 'not_available'
    if ratio_col is not None:
        ratio = pd.to_numeric(out[ratio_col], errors='coerce')
        ratio_source = f'column:{ratio_col}'
        if ratio.dropna().max() > 1.5:
            ratio = ratio / 100.0
            ratio_source += '_percent_to_ratio'
    elif in_area_col is not None and grid_area_col is not None:
        in_area = pd.to_numeric(out[in_area_col], errors='coerce')
        grid_area = pd.to_numeric(out[grid_area_col], errors='coerce')
        ratio = in_area / grid_area.replace(0, np.nan)
        ratio_source = f'computed:{in_area_col}/{grid_area_col}'
    else:
        positive_area = geometry_area[geometry_area > 0].dropna()
        if len(positive_area) > 0:
            ref_area = float(positive_area.median())
            if ref_area > 0:
                ratio = geometry_area / ref_area
                ratio_source = 'estimated:projected_geometry_area/median_geometry_area'
        else:
            ref_area = np.nan
    ratio = pd.to_numeric(ratio, errors='coerce').clip(lower=0.0, upper=1.0)
    out['type2_boundary_geometry_area_m2'] = geometry_area
    out['type2_boundary_area_ratio'] = ratio
    out['type2_boundary_ratio_source'] = ratio_source
    return (out, ratio_source)

def apply_type2_boundary_filter_to_grid(grid_proj_gdf):
    (gdf, ratio_source) = resolve_boundary_area_metrics(grid_proj_gdf)
    if not getattr(config, 'ENABLE_TYPE2_BOUNDARY_FILTER', True):
        gdf['type2_boundary_keep'] = True
        gdf['type2_boundary_filter_reason'] = 'disabled'
        return (gdf, {'boundary_filter_enabled': False, 'boundary_ratio_source': ratio_source, 'before_boundary_filter': int(len(gdf)), 'after_boundary_filter': int(len(gdf)), 'removed_by_boundary_filter': 0})
    keep = pd.Series(True, index=gdf.index)
    min_ratio = getattr(config, 'MIN_IN_CITY_AREA_RATIO_FOR_TYPE2', None)
    if min_ratio is not None:
        ratio = pd.to_numeric(gdf['type2_boundary_area_ratio'], errors='coerce')
        keep = keep & ratio.notna() & (ratio >= float(min_ratio))
    min_in_area = getattr(config, 'MIN_IN_CITY_AREA_M2_FOR_TYPE2', None)
    if min_in_area is not None:
        area = pd.to_numeric(gdf['type2_boundary_geometry_area_m2'], errors='coerce')
        keep = keep & area.notna() & (area >= float(min_in_area))
    min_geom_area = getattr(config, 'MIN_GRID_GEOMETRY_AREA_M2_FOR_TYPE2', None)
    if min_geom_area is not None:
        area = pd.to_numeric(gdf['type2_boundary_geometry_area_m2'], errors='coerce')
        keep = keep & area.notna() & (area >= float(min_geom_area))
    gdf['type2_boundary_keep'] = keep.astype(bool)
    gdf['type2_boundary_filter_reason'] = np.where(gdf['type2_boundary_keep'], 'keep', 'drop_boundary_fragment')
    stats = {'boundary_filter_enabled': True, 'boundary_ratio_source': ratio_source, 'min_in_city_area_ratio_for_type2': min_ratio, 'min_in_city_area_m2_for_type2': min_in_area, 'min_grid_geometry_area_m2_for_type2': min_geom_area, 'before_boundary_filter': int(len(gdf)), 'after_boundary_filter': int(gdf['type2_boundary_keep'].sum()), 'removed_by_boundary_filter': int((~gdf['type2_boundary_keep']).sum()), 'mean_type2_boundary_area_ratio': float(pd.to_numeric(gdf['type2_boundary_area_ratio'], errors='coerce').mean()), 'min_type2_boundary_area_ratio': float(pd.to_numeric(gdf['type2_boundary_area_ratio'], errors='coerce').min()), 'median_type2_boundary_area_ratio': float(pd.to_numeric(gdf['type2_boundary_area_ratio'], errors='coerce').median())}
    return (gdf, stats)

def build_global_safe_pool_from_datasets(train_pos_df, val_pos_df, test_pos_df, grid_proj_gdf, global_positive_ids):
    need_grid_cols = [UNIQUE_ID_COL, LONGITUDE_COL, LATITUDE_COL, 'x_m', 'y_m', 'geometry']
    missing_grid_cols = [c for c in need_grid_cols if c not in grid_proj_gdf.columns]
    if missing_grid_cols:
        raise KeyError(f'grid_proj_gdf 缺少必要列：{missing_grid_cols}')
    positive_parts = []
    for (dataset_name, pos_df) in [('Train', train_pos_df), ('Val', val_pos_df), ('Test', test_pos_df)]:
        part = pos_df.copy()
        required_cols = [UNIQUE_ID_COL, LONGITUDE_COL, LATITUDE_COL]
        missing = [c for c in required_cols if c not in part.columns]
        if missing:
            raise KeyError(f'[{dataset_name}] 正样本缺少构建缓冲区所需字段：{missing}')
        part[UNIQUE_ID_COL] = part[UNIQUE_ID_COL].apply(clean_id)
        part[LONGITUDE_COL] = pd.to_numeric(part[LONGITUDE_COL], errors='coerce')
        part[LATITUDE_COL] = pd.to_numeric(part[LATITUDE_COL], errors='coerce')
        part = part.dropna(subset=[LONGITUDE_COL, LATITUDE_COL]).copy()
        part = part[part[UNIQUE_ID_COL] != ''].copy()
        part[config.DATASET_COL] = dataset_name
        positive_parts.append(part)
    all_positive_df = pd.concat(positive_parts, ignore_index=True)
    if len(all_positive_df) == 0:
        raise ValueError('Train / Val / Test 正样本均缺少有效经纬度，无法构建全局安全候选池。')
    gdf = grid_proj_gdf.copy()
    gdf[UNIQUE_ID_COL] = gdf[UNIQUE_ID_COL].apply(clean_id)
    if gdf.crs is None:
        raise ValueError('grid_proj_gdf 缺少 CRS，无法进行正样本缓冲区空间排除。')
    positive_gdf = gpd.GeoDataFrame(all_positive_df.copy(), geometry=gpd.points_from_xy(all_positive_df[LONGITUDE_COL], all_positive_df[LATITUDE_COL]), crs='EPSG:4326').to_crs(gdf.crs)
    buffer_dist = float(config.GLOBAL_EXCLUDE_BUFFER)
    positive_buffer_union = unary_union(positive_gdf.geometry.buffer(buffer_dist))
    grid_centroids = gpd.GeoSeries(gpd.points_from_xy(gdf['x_m'], gdf['y_m']), crs=gdf.crs, index=gdf.index)
    in_positive_buffer_centroid = grid_centroids.within(positive_buffer_union)
    in_positive_buffer = gdf.geometry.intersects(positive_buffer_union)
    extra_excluded_by_strict = int((in_positive_buffer & ~in_positive_buffer_centroid).sum())
    positive_id_set = {clean_id(x) for x in global_positive_ids if clean_id(x) != ''}
    is_global_positive = gdf[UNIQUE_ID_COL].isin(positive_id_set)
    (gdf, boundary_stats) = apply_type2_boundary_filter_to_grid(gdf)
    boundary_keep = gdf['type2_boundary_keep'].astype(bool)
    pre_boundary_safe_mask = ~in_positive_buffer & ~is_global_positive
    safe_mask = pre_boundary_safe_mask & boundary_keep
    boundary_keep_cols = [UNIQUE_ID_COL, LONGITUDE_COL, LATITUDE_COL, 'x_m', 'y_m', 'type2_boundary_geometry_area_m2', 'type2_boundary_area_ratio', 'type2_boundary_ratio_source', 'type2_boundary_keep', 'type2_boundary_filter_reason']
    boundary_keep_cols = [c for c in boundary_keep_cols if c in gdf.columns]
    safe_pool = gdf.loc[safe_mask, boundary_keep_cols].copy().drop_duplicates(subset=[UNIQUE_ID_COL]).reset_index(drop=True)
    try:
        boundary_report_cols = [UNIQUE_ID_COL, 'type2_boundary_geometry_area_m2', 'type2_boundary_area_ratio', 'type2_boundary_ratio_source', 'type2_boundary_keep', 'type2_boundary_filter_reason']
        boundary_report_cols = [c for c in boundary_report_cols if c in gdf.columns]
        boundary_report = gdf[boundary_report_cols].copy()
        boundary_report['is_in_dataset_positive_buffer'] = in_positive_buffer.values
        boundary_report['is_global_positive_grid'] = is_global_positive.values
        boundary_report['pre_boundary_safe_candidate'] = pre_boundary_safe_mask.values
        boundary_report['final_type2_safe_candidate'] = safe_mask.values
        boundary_report.to_csv(config.TYPE2_BOUNDARY_FILTER_REPORT_CSV, index=False, encoding='utf-8-sig')
    except Exception as e:
        print(f'⚠️ Type2边界残片过滤诊断保存失败：{e}')
    buffer_stats = {'total_grid_count': int(len(gdf)), 'dataset_positive_sample_count': int(len(positive_gdf)), 'dataset_positive_unique_grid_count': int(all_positive_df[UNIQUE_ID_COL].nunique()), 'global_positive_grid_count': int(is_global_positive.sum()), 'buffer_excluded_grid_count': int(in_positive_buffer.sum()), 'buffer_excluded_grid_count_centroid_only': int(in_positive_buffer_centroid.sum()), 'buffer_extra_excluded_by_strict_intersects': int(extra_excluded_by_strict), 'boundary_filter_enabled': bool(boundary_stats.get('boundary_filter_enabled', False)), 'boundary_ratio_source': boundary_stats.get('boundary_ratio_source', ''), 'boundary_filter_before_count': int(boundary_stats.get('before_boundary_filter', len(gdf))), 'boundary_filter_after_count': int(boundary_stats.get('after_boundary_filter', len(gdf))), 'boundary_filter_removed_count': int(boundary_stats.get('removed_by_boundary_filter', 0)), 'pre_boundary_safe_pool_count': int(pre_boundary_safe_mask.sum()), 'pre_boundary_safe_removed_by_boundary_filter': int((pre_boundary_safe_mask & ~boundary_keep).sum()), 'buffer_exclude_mode': 'strict_grid_geometry_intersects_train_val_test_positive_buffer', 'safe_pool_count': int(len(safe_pool)), 'global_exclude_buffer_m': float(buffer_dist)}
    print('✅ 全局安全候选池构建完成：')
    print(f"   全部网格数：{buffer_stats['total_grid_count']}")
    print(f"   Train/Val/Test正样本数：{buffer_stats['dataset_positive_sample_count']}")
    print(f"   Train/Val/Test正样本唯一网格数：{buffer_stats['dataset_positive_unique_grid_count']}")
    print(f"   正样本网格排除数：{buffer_stats['global_positive_grid_count']}")
    print(f"   正样本缓冲区排除模式：{buffer_stats['buffer_exclude_mode']}")
    print(f"   正样本缓冲区排除数（严格面相交口径）：{buffer_stats['buffer_excluded_grid_count']}")
    print(f"   正样本缓冲区排除数（质心口径，仅诊断）：{buffer_stats['buffer_excluded_grid_count_centroid_only']}")
    print(f"   严格口径相比质心口径额外排除：{buffer_stats['buffer_extra_excluded_by_strict_intersects']}")
    print(f"   Type2边界残片过滤：enabled={buffer_stats.get('boundary_filter_enabled')}, ratio_source={buffer_stats.get('boundary_ratio_source')}")
    print(f"   Type2边界过滤前网格数：{buffer_stats.get('boundary_filter_before_count')}")
    print(f"   Type2边界过滤后网格数：{buffer_stats.get('boundary_filter_after_count')}")
    print(f"   边界过滤删除网格数：{buffer_stats.get('boundary_filter_removed_count')}")
    print(f"   缓冲区外安全候选中被边界过滤删除：{buffer_stats.get('pre_boundary_safe_removed_by_boundary_filter')}")
    print(f"   安全候选池网格数：{buffer_stats['safe_pool_count']}")
    if len(safe_pool) == 0:
        raise ValueError('global_safe_pool 为空。请检查：1) GLOBAL_EXCLUDE_BUFFER 是否过大；2) Train/Val/Test正样本经纬度是否正确；3) 网格 CRS 与 PROJECT_CRS 是否合理。')
    return (safe_pool, buffer_stats)

def load_kg_edge_df():
    if not os.path.exists(config.EDGE_TABLE):
        raise FileNotFoundError(f'未找到 KG 边表：{config.EDGE_TABLE}')
    edge_df = read_csv_robust(config.EDGE_TABLE, name='KG 边表', required_cols=None)
    lower_cols = {str(c).strip().lower(): c for c in edge_df.columns}
    rename_map = {}
    src_candidates = ['src', 'source', 'subject', 'head', 'from', '源节点', '起点', '头实体', '实体1']
    dst_candidates = ['dst', 'target', 'object', 'tail', 'to', '目标节点', '终点', '尾实体', '实体2']
    rel_candidates = ['rel', 'relation', 'predicate', 'type', 'edge_type', '关系', '边类型', '谓词']
    for c in src_candidates:
        key = c.lower()
        if key in lower_cols:
            rename_map[lower_cols[key]] = 'src'
            break
    for c in dst_candidates:
        key = c.lower()
        if key in lower_cols:
            rename_map[lower_cols[key]] = 'dst'
            break
    for c in rel_candidates:
        key = c.lower()
        if key in lower_cols:
            rename_map[lower_cols[key]] = 'rel'
            break
    edge_df = edge_df.rename(columns=rename_map)
    required = ['src', 'dst', 'rel']
    missing = [c for c in required if c not in edge_df.columns]
    if missing:
        raise KeyError(f'KG 边表缺少必要列：{missing}。当前列名为：{list(edge_df.columns)}。请确认哪几列分别表示源节点、目标节点、关系。')
    edge_df = edge_df.dropna(subset=required).copy()
    edge_df['src'] = edge_df['src'].astype(str).str.strip()
    edge_df['dst'] = edge_df['dst'].astype(str).str.strip()
    edge_df['rel'] = edge_df['rel'].astype(str).str.strip()
    print(f'✅ KG 边表读取完成：{len(edge_df)} 条边')
    print(f'   KG 边表列名：{list(edge_df.columns)}')
    return edge_df

def is_static_level_relation(rel):
    rel = str(rel)
    return 'hasStaticLevel' in rel or 'staticLevel' in rel or 'AttributeLevel' in rel or ('属性等级' in rel) or ('静态属性' in rel)

def is_adjacent_relation(rel):
    rel = str(rel)
    return 'adjacentTo' in rel or 'adjacent' in rel or '邻接' in rel or ('相邻' in rel)
_GRID_URI_BY_CANONICAL_ID = {}
_GRID_URI_LOOKUP_CONFIGURED = False

def configure_grid_uri_lookup_from_mapping(mapping_df, id_col='unique_id', uri_col='grid_uri', graph_grid_uris=None):
    global _GRID_URI_BY_CANONICAL_ID, _GRID_URI_LOOKUP_CONFIGURED
    required = [id_col, uri_col]
    missing = [column for column in required if column not in mapping_df.columns]
    if missing:
        raise KeyError(f'grid_mapping.csv缺少字段：{missing}')
    frame = mapping_df[required].copy()
    frame[id_col] = frame[id_col].map(clean_id)
    frame[uri_col] = frame[uri_col].astype(str).str.strip()
    frame = frame[frame[id_col].ne('') & frame[uri_col].ne('')].copy()
    duplicate_ids = frame.loc[frame[id_col].duplicated(keep=False), id_col].unique().tolist()
    if duplicate_ids:
        examples = frame[frame[id_col].isin(duplicate_ids[:10])].to_dict('records')
        raise ValueError(f'grid_mapping.csv规范化后存在重复网格ID：{examples}')
    duplicate_uris = frame.loc[frame[uri_col].duplicated(keep=False), uri_col].unique().tolist()
    if duplicate_uris:
        examples = frame[frame[uri_col].isin(duplicate_uris[:10])].to_dict('records')
        raise ValueError(f'grid_mapping.csv存在一个URI对应多个网格ID：{examples}')
    mapping = dict(zip(frame[id_col], frame[uri_col]))
    if not mapping:
        raise ValueError('grid_mapping.csv没有可用的unique_id→grid_uri记录。')
    graph_set = None
    missing_in_graph = []
    extra_graph = []
    if graph_grid_uris is not None:
        graph_set = {str(value).strip() for value in graph_grid_uris if str(value).strip()}
        missing_in_graph = sorted(set(mapping.values()) - graph_set)
        extra_graph = sorted(graph_set - set(mapping.values()))
        if missing_in_graph:
            raise ValueError(f'grid_mapping.csv中的Grid URI未出现在当前KG边表grid_attrs中：count={len(missing_in_graph)}, examples={missing_in_graph[:20]}')
    _GRID_URI_BY_CANONICAL_ID = mapping
    _GRID_URI_LOOKUP_CONFIGURED = True
    examples = list(mapping.items())[:5]
    print('✅ 已使用grid_mapping.csv配置权威KG网格映射：')
    print(f'   mapping网格数：{len(mapping)}')
    if graph_set is not None:
        print(f'   KG具有属性的网格数：{len(graph_set)}')
        print(f'   KG中未出现在mapping的网格数：{len(extra_graph)}')
    print(f'   示例：{examples}')
    return {'mapping_grid_count': int(len(mapping)), 'graph_grid_count': int(len(graph_set)) if graph_set is not None else None, 'mapping_uri_missing_in_graph_count': int(len(missing_in_graph)), 'graph_uri_missing_in_mapping_count': int(len(extra_graph)), 'resolved_examples': examples}

def grid_id_to_uri(gid):
    canonical = clean_id(gid)
    if _GRID_URI_LOOKUP_CONFIGURED:
        return _GRID_URI_BY_CANONICAL_ID.get(canonical, '')
    return f'http://example.org/landslide_kg/Grid_{canonical}'

def normalize_attr_text(x):
    if pd.isna(x):
        return ''
    s = str(x).strip()
    try:
        from urllib.parse import unquote
        s = unquote(s)
    except Exception:
        pass
    return s.lower()

def should_keep_kg_attribute_level(attr_uri):
    if not getattr(config, 'ENABLE_KG_ATTRIBUTE_SEMANTIC_FILTER', True):
        return (True, 'filter_disabled')
    text_val = normalize_attr_text(attr_uri)
    for kw in getattr(config, 'KG_ATTRIBUTE_EXCLUDE_KEYWORDS', []):
        kw_l = str(kw).lower().strip()
        if kw_l and kw_l in text_val:
            return (False, f'exclude_keyword:{kw}')
    return (True, 'keep_environment_attribute')

def infer_attribute_name_for_terminal(attr_uri):
    text_val = normalize_attr_text(attr_uri)
    for name in getattr(config, 'KG_ENV_ATTRIBUTE_NAME_HINTS', []):
        if str(name).lower() in text_val:
            return str(name)
    if 'attributelevel_' in text_val:
        return text_val.split('attributelevel_', 1)[-1]
    return str(attr_uri)

def print_kg_attribute_filter_terminal_summary(report_df, top_n=None):
    if not getattr(config, 'PRINT_KG_ATTRIBUTE_FILTER_SUMMARY', True):
        return
    if report_df is None or len(report_df) == 0:
        print('⚠️ KG属性等级过滤摘要：report_df 为空，无法输出实际使用清单。')
        return
    if top_n is None:
        top_n = int(getattr(config, 'PRINT_KG_ATTRIBUTE_FILTER_TOP_N', 80))
    rep = report_df.copy()
    rep['attribute_name_inferred'] = rep['attribute_level_uri'].map(infer_attribute_name_for_terminal)
    kept = rep[rep['keep_for_type2_indicators'] == True].copy()
    dropped = rep[rep['keep_for_type2_indicators'] == False].copy()
    kept_attr_levels = kept['attribute_level_uri'].drop_duplicates()
    dropped_attr_levels = dropped['attribute_level_uri'].drop_duplicates()
    print('\n' + '=' * 100)
    print('KG AttributeLevel 语义过滤终端摘要')
    print('=' * 100)
    print(f'参与 Type2 指标计算的 AttributeLevel 节点数：{len(kept_attr_levels)}')
    print(f'被排除的 AttributeLevel 节点数：{len(dropped_attr_levels)}')
    print(f'过滤诊断文件：{config.KG_ATTRIBUTE_FILTER_REPORT_CSV}')
    kept_field_counts = kept[['attribute_name_inferred', 'attribute_level_uri']].drop_duplicates().groupby('attribute_name_inferred').size().sort_values(ascending=False)
    dropped_reason_counts = dropped[['attribute_level_uri', 'filter_reason']].drop_duplicates().groupby('filter_reason').size().sort_values(ascending=False)
    print('\n【实际参与指标计算的环境属性字段/识别名】')
    if len(kept_field_counts) == 0:
        print('  无')
    else:
        for (name, cnt) in kept_field_counts.items():
            print(f'  - {name}: {int(cnt)} 个 AttributeLevel')
    print('\n【被排除的 AttributeLevel 原因统计】')
    if len(dropped_reason_counts) == 0:
        print('  无')
    else:
        for (reason, cnt) in dropped_reason_counts.items():
            print(f'  - {reason}: {int(cnt)} 个 AttributeLevel')
    print(f'\n【参与计算的 AttributeLevel 示例，最多 {top_n} 个】')
    if len(kept_attr_levels) == 0:
        print('  无')
    else:
        for uri in kept_attr_levels.head(top_n).tolist():
            print(f'  - {uri}')
    if len(dropped_attr_levels) > 0:
        print(f'\n【被排除的 AttributeLevel 示例，最多 {top_n} 个】')
        drop_show = dropped[['attribute_level_uri', 'filter_reason']].drop_duplicates().head(top_n)
        for (_, row) in drop_show.iterrows():
            print(f"  - {row['attribute_level_uri']} | {row['filter_reason']}")
    admin_keywords = ['省', '市', '县', 'province', 'city', 'county', '福建', '三明']
    kept_admin_like = []
    for uri in kept_attr_levels.tolist():
        u = normalize_attr_text(uri)
        if any((str(k).lower() in u for k in admin_keywords)):
            kept_admin_like.append(uri)
    print('\n【行政区划进入指标计算检查】')
    if kept_admin_like:
        print('  ⚠️ 警告：以下 AttributeLevel 仍可能是行政区划，请检查 KG_ATTRIBUTE_EXCLUDE_KEYWORDS：')
        for uri in kept_admin_like[:top_n]:
            print(f'    - {uri}')
    else:
        print('  ✅ 未发现省/市/县/福建/三明等行政区划 AttributeLevel 进入指标计算。')
    print('=' * 100 + '\n')

def filter_kg_attribute_structures(grid_attrs, attr_grids):
    kept_grid_attrs = {}
    kept_attr_grids = {}
    report_rows = []
    for (grid_uri, attrs) in grid_attrs.items():
        for attr_uri in attrs:
            (keep, reason) = should_keep_kg_attribute_level(attr_uri)
            report_rows.append({'grid_uri': grid_uri, 'attribute_level_uri': attr_uri, 'keep_for_type2_indicators': bool(keep), 'filter_reason': reason})
            if not keep:
                continue
            kept_grid_attrs.setdefault(grid_uri, set()).add(attr_uri)
            kept_attr_grids.setdefault(attr_uri, set()).add(grid_uri)
    report_df = pd.DataFrame(report_rows)
    try:
        report_df.to_csv(config.KG_ATTRIBUTE_FILTER_REPORT_CSV, index=False, encoding='utf-8-sig')
        print(f'✅ KG属性等级过滤诊断已保存：{config.KG_ATTRIBUTE_FILTER_REPORT_CSV}')
    except Exception as e:
        print(f'⚠️ KG属性等级过滤诊断保存失败：{e}')
    print_kg_attribute_filter_terminal_summary(report_df)
    return (kept_grid_attrs, kept_attr_grids, report_df)

def extract_graph_structures(edge_df):
    edge_df = edge_df.copy()
    edge_df.columns = [str(c).strip() for c in edge_df.columns]
    required = ['src', 'dst', 'rel']
    missing = [c for c in required if c not in edge_df.columns]
    if missing:
        raise KeyError(f'extract_graph_structures 输入边表缺少列：{missing}，当前列名为：{list(edge_df.columns)}')
    edge_df = edge_df.dropna(subset=required).copy()
    edge_df['src'] = edge_df['src'].astype(str).str.strip()
    edge_df['dst'] = edge_df['dst'].astype(str).str.strip()
    edge_df['rel'] = edge_df['rel'].astype(str).str.strip()
    node_set = set(edge_df['src']).union(set(edge_df['dst']))
    node_list = sorted(node_set)
    adj_all = {n: set() for n in node_list}
    grid_attrs = {}
    attr_grids = {}
    grid_neighbors = {}
    for (_, row) in edge_df.iterrows():
        s = str(row['src'])
        d = str(row['dst'])
        rel = str(row['rel'])
        adj_all.setdefault(s, set()).add(d)
        adj_all.setdefault(d, set()).add(s)
        if is_static_level_relation(rel):
            if 'Grid_' in s and 'AttributeLevel_' in d:
                grid_attrs.setdefault(s, set()).add(d)
                attr_grids.setdefault(d, set()).add(s)
            elif 'AttributeLevel_' in s and 'Grid_' in d:
                grid_attrs.setdefault(d, set()).add(s)
                attr_grids.setdefault(s, set()).add(d)
        if is_adjacent_relation(rel) and 'Grid_' in s and ('Grid_' in d):
            grid_neighbors.setdefault(s, set()).add(d)
            grid_neighbors.setdefault(d, set()).add(s)
    raw_grid_attr_edge_count = int(sum((len(v) for v in grid_attrs.values())))
    raw_attr_node_count = int(len(attr_grids))
    (grid_attrs, attr_grids, attr_filter_report_df) = filter_kg_attribute_structures(grid_attrs, attr_grids)
    filtered_grid_attr_edge_count = int(sum((len(v) for v in grid_attrs.values())))
    filtered_attr_node_count = int(len(attr_grids))
    removed_grid_attr_edge_count = raw_grid_attr_edge_count - filtered_grid_attr_edge_count
    print('✅ KG属性等级语义过滤完成：')
    print(f'   过滤前 Grid-AttributeLevel 关系数：{raw_grid_attr_edge_count}')
    print(f'   过滤后 Grid-AttributeLevel 关系数：{filtered_grid_attr_edge_count}')
    print(f'   删除的非环境属性关系数：{removed_grid_attr_edge_count}')
    print(f'   过滤前 AttributeLevel 节点数：{raw_attr_node_count}')
    print(f'   过滤后 AttributeLevel 节点数：{filtered_attr_node_count}')
    print('✅ KG 图结构提取完成：')
    print(f'   节点数：{len(node_list)}')
    print(f'   具有环境属性等级的网格数：{len(grid_attrs)}')
    print(f'   环境属性等级节点数：{len(attr_grids)}')
    print(f'   具有邻接关系的网格数：{len(grid_neighbors)}')
    if len(grid_attrs) == 0:
        rel_examples = edge_df['rel'].value_counts().head(10).to_dict()
        raise ValueError(f'KG 中没有解析到 Grid-AttributeLevel 静态属性等级关系。关系列 rel 的前10类统计为：{rel_examples}。请检查 rel 是否包含 hasStaticLevel，且 src/dst 是否包含 Grid_ 与 AttributeLevel_。')
    return {'adj_all': adj_all, 'node_list': node_list, 'grid_attrs': grid_attrs, 'grid_static_levels': grid_attrs, 'attr_grids': attr_grids, 'grid_neighbors': grid_neighbors, 'kg_attribute_filter_report': attr_filter_report_df, 'kg_attribute_filter_stats': {'raw_grid_attr_edge_count': raw_grid_attr_edge_count, 'filtered_grid_attr_edge_count': filtered_grid_attr_edge_count, 'removed_grid_attr_edge_count': removed_grid_attr_edge_count, 'raw_attr_node_count': raw_attr_node_count, 'filtered_attr_node_count': filtered_attr_node_count}}

def build_level_idf(grid_static_levels, attr_stats_df=None):
    if attr_stats_df is not None and len(attr_stats_df) > 0:
        tmp = attr_stats_df.copy()
        tmp.columns = [str(c).strip() for c in tmp.columns]
        if 'attribute_level_uri' in tmp.columns and 'idf_weight' in tmp.columns:
            return dict(zip(tmp['attribute_level_uri'].astype(str), tmp['idf_weight'].astype(float)))
    all_grids = list(grid_static_levels.keys())
    n = len(all_grids)
    df_count = {}
    for (_, levels) in grid_static_levels.items():
        for lv in levels:
            df_count[lv] = df_count.get(lv, 0) + 1
    idf = {}
    for (lv, cnt) in df_count.items():
        idf[lv] = float(np.log((n + 1) / (cnt + 1)) + 1.0)
    return idf

def normalize_minmax(values, min_v=None, max_v=None):
    s = pd.to_numeric(pd.Series(values), errors='coerce').fillna(0.0)
    if min_v is None:
        min_v = float(s.min()) if len(s) > 0 else 0.0
    if max_v is None:
        max_v = float(s.max()) if len(s) > 0 else 1.0
    if abs(max_v - min_v) < 1e-12:
        return (pd.Series(np.zeros(len(s)), index=s.index), float(min_v), float(max_v))
    return ((s - min_v) / (max_v - min_v), float(min_v), float(max_v))

def jaccard(a, b):
    a = set(a)
    b = set(b)
    if len(a) == 0 and len(b) == 0:
        return 0.0
    return float(len(a & b) / max(len(a | b), 1))

def positive_grid_uris(pos_df):
    return [grid_id_to_uri(clean_id(x)) for x in pos_df[UNIQUE_ID_COL].dropna().tolist() if clean_id(x) != '']

def candidate_grid_uris_from_df(df):
    return [grid_id_to_uri(clean_id(x)) for x in df[UNIQUE_ID_COL].dropna().tolist() if clean_id(x) != '']

def compute_attribute_evidence_weights(train_pos_gids, candidate_gids, grid_attrs, attr_grids, eps=1e-06):
    pos_set = set(train_pos_gids)
    cand_set = set(candidate_gids)
    n_pos = max(len(pos_set), 1)
    n_cand = max(len(cand_set), 1)
    rows = []
    for attr in sorted(attr_grids.keys()):
        grids_with_attr = set(attr_grids.get(attr, set()))
        pos_count = len(grids_with_attr & pos_set)
        cand_count = len(grids_with_attr & cand_set)
        p_pos = (pos_count + eps) / (n_pos + eps)
        p_cand = (cand_count + eps) / (n_cand + eps)
        iv = float(np.log(p_pos / p_cand))
        rows.append({'attribute_level_uri': attr, 'pos_count': int(pos_count), 'candidate_count': int(cand_count), 'iv': iv, 'evidence_type': 'risk' if iv > 0 else 'counter'})
    evidence_df = pd.DataFrame(rows)
    attr_iv_map = dict(zip(evidence_df['attribute_level_uri'], evidence_df['iv'])) if len(evidence_df) > 0 else {}
    return (evidence_df, attr_iv_map)

def compute_pair_evidence_weights(train_pos_gids, candidate_gids, grid_attrs, min_count=5, eps=1e-06):
    pos_set = set(train_pos_gids)
    cand_set = set(candidate_gids)
    pos_pair_count = {}
    cand_pair_count = {}
    for gid in pos_set:
        attrs = sorted(grid_attrs.get(gid, set()))
        for pair in combinations(attrs, 2):
            pos_pair_count[pair] = pos_pair_count.get(pair, 0) + 1
    for gid in cand_set:
        attrs = sorted(grid_attrs.get(gid, set()))
        for pair in combinations(attrs, 2):
            cand_pair_count[pair] = cand_pair_count.get(pair, 0) + 1
    n_pos = max(len(pos_set), 1)
    n_cand = max(len(cand_set), 1)
    rows = []
    for pair in sorted(set(pos_pair_count.keys()) | set(cand_pair_count.keys())):
        pc = int(pos_pair_count.get(pair, 0))
        cc = int(cand_pair_count.get(pair, 0))
        if pc + cc < min_count:
            continue
        p_pos = (pc + eps) / (n_pos + eps)
        p_cand = (cc + eps) / (n_cand + eps)
        pair_iv = float(np.log(p_pos / p_cand))
        rows.append({'attr_i': pair[0], 'attr_j': pair[1], 'pos_pair_count': pc, 'candidate_pair_count': cc, 'pair_iv': pair_iv, 'pair_type': 'risk_pair' if pair_iv > 0 else 'counter_pair'})
    pair_df = pd.DataFrame(rows)
    pair_iv_map = {}
    if len(pair_df) > 0:
        for (_, row) in pair_df.iterrows():
            pair_iv_map[tuple(sorted([row['attr_i'], row['attr_j']]))] = float(row['pair_iv'])
    return (pair_df, pair_iv_map)

def compute_risk_path_closure_uri(g_uri, grid_attrs, attr_iv_map, pair_iv_map):
    attrs = sorted(grid_attrs.get(g_uri, set()))
    c_attr = sum((max(float(attr_iv_map.get(a, 0.0)), 0.0) for a in attrs))
    c_pair = 0.0
    for (ai, aj) in combinations(attrs, 2):
        c_pair += max(float(pair_iv_map.get(tuple(sorted([ai, aj])), 0.0)), 0.0)
    return float(c_attr + c_pair)

def compute_counter_evidence_uri(g_uri, grid_attrs, attr_iv_map, pair_iv_map):
    attrs = sorted(grid_attrs.get(g_uri, set()))
    e_attr = sum((max(-float(attr_iv_map.get(a, 0.0)), 0.0) for a in attrs))
    e_pair = 0.0
    for (ai, aj) in combinations(attrs, 2):
        e_pair += max(-float(pair_iv_map.get(tuple(sorted([ai, aj])), 0.0)), 0.0)
    return float(e_attr + e_pair)

def get_khop_neighbors(g_uri, grid_neighbors, k=2):
    visited = {g_uri}
    q = deque([(g_uri, 0)])
    out = []
    while q:
        (cur, depth) = q.popleft()
        if depth >= k:
            continue
        for nb in grid_neighbors.get(cur, set()):
            if nb in visited:
                continue
            visited.add(nb)
            nd = depth + 1
            out.append((nb, nd))
            q.append((nb, nd))
    return out

def compute_neighbor_exposure_uri(g_uri, grid_attrs, grid_neighbors, risk_closure_map, k=2, decay=0.6):
    attrs_g = grid_attrs.get(g_uri, set())
    total = 0.0
    for (nb, depth) in get_khop_neighbors(g_uri, grid_neighbors, k=k):
        attrs_nb = grid_attrs.get(nb, set())
        sim = jaccard(attrs_g, attrs_nb)
        risk = float(risk_closure_map.get(nb, 0.0))
        total += decay ** depth * sim * risk
    return float(total)

def summarize_top_evidence_uri(g_uri, grid_attrs, attr_iv_map, pair_iv_map, topk=3):
    attrs = sorted(grid_attrs.get(g_uri, set()))
    risk_items = []
    counter_items = []
    for a in attrs:
        iv = float(attr_iv_map.get(a, 0.0))
        if iv > 0:
            risk_items.append((f'attr:{a}', iv))
        elif iv < 0:
            counter_items.append((f'attr:{a}', -iv))
    for (ai, aj) in combinations(attrs, 2):
        key = tuple(sorted([ai, aj]))
        piv = float(pair_iv_map.get(key, 0.0))
        if piv > 0:
            risk_items.append((f'pair:{ai}|{aj}', piv))
        elif piv < 0:
            counter_items.append((f'pair:{ai}|{aj}', -piv))
    risk_items = sorted(risk_items, key=lambda x: x[1], reverse=True)[:topk]
    counter_items = sorted(counter_items, key=lambda x: x[1], reverse=True)[:topk]
    return (';'.join([f'{k}={v:.4f}' for (k, v) in risk_items]), ';'.join([f'{k}={v:.4f}' for (k, v) in counter_items]))

def enrich_candidate_pool_kg(cand_df, type2_model, structures, fit_stats=False):
    if len(cand_df) == 0:
        return cand_df.copy()
    grid_attrs = structures.get('grid_attrs', structures.get('grid_static_levels', {}))
    grid_neighbors = structures.get('grid_neighbors', {})
    attr_iv_map = type2_model.get('attr_iv_map', {})
    pair_iv_map = type2_model.get('pair_iv_map', {})
    risk_closure_all = type2_model.get('risk_closure_all', {})
    out = cand_df.copy().reset_index(drop=True)
    risk_vals = []
    counter_vals = []
    neighbor_vals = []
    attr_counts = []
    risk_paths = []
    counter_paths = []
    for (_, row) in out.iterrows():
        g_uri = grid_id_to_uri(clean_id(row[UNIQUE_ID_COL]))
        r = compute_risk_path_closure_uri(g_uri, grid_attrs, attr_iv_map, pair_iv_map)
        c = compute_counter_evidence_uri(g_uri, grid_attrs, attr_iv_map, pair_iv_map)
        b = compute_neighbor_exposure_uri(g_uri, grid_attrs, grid_neighbors, risk_closure_all, k=type2_model.get('neighbor_k', 2), decay=type2_model.get('neighbor_decay', 0.6))
        (rp, cp) = summarize_top_evidence_uri(g_uri, grid_attrs, attr_iv_map, pair_iv_map, topk=config.ATTR_TOPK)
        risk_vals.append(r)
        counter_vals.append(c)
        neighbor_vals.append(b)
        attr_counts.append(len(grid_attrs.get(g_uri, set())))
        risk_paths.append(rp)
        counter_paths.append(cp)
    out['risk_path_closure'] = risk_vals
    out['counter_evidence'] = counter_vals
    out['neighbor_exposure'] = neighbor_vals
    out['kg_attr_count'] = attr_counts
    out['top_risk_paths'] = risk_paths
    out['top_counter_paths'] = counter_paths
    if fit_stats or 'norm_stats' not in type2_model:
        (risk_norm, rmin, rmax) = normalize_minmax(out['risk_path_closure'])
        (counter_norm, cmin, cmax) = normalize_minmax(out['counter_evidence'])
        (neighbor_norm, nmin, nmax) = normalize_minmax(out['neighbor_exposure'])
        type2_model['norm_stats'] = {'risk_path_closure': {'min': rmin, 'max': rmax}, 'counter_evidence': {'min': cmin, 'max': cmax}, 'neighbor_exposure': {'min': nmin, 'max': nmax}}
    else:
        ns = type2_model['norm_stats']
        (risk_norm, _, _) = normalize_minmax(out['risk_path_closure'], ns['risk_path_closure']['min'], ns['risk_path_closure']['max'])
        (counter_norm, _, _) = normalize_minmax(out['counter_evidence'], ns['counter_evidence']['min'], ns['counter_evidence']['max'])
        (neighbor_norm, _, _) = normalize_minmax(out['neighbor_exposure'], ns['neighbor_exposure']['min'], ns['neighbor_exposure']['max'])
    out['risk_closure_norm'] = risk_norm.clip(0, 1).values
    out['counter_evidence_norm'] = counter_norm.clip(0, 1).values
    out['neighbor_exposure_norm'] = neighbor_norm.clip(0, 1).values
    out['negative_reliability'] = float(config.GATER_WEIGHT_R) * (1.0 - out['risk_closure_norm'].astype(float)) + float(config.GATER_WEIGHT_C) * out['counter_evidence_norm'].astype(float) + float(config.GATER_WEIGHT_N) * (1.0 - out['neighbor_exposure_norm'].astype(float))
    out['gater_w3_score'] = out['negative_reliability']
    out['susceptibility_consistency'] = out['risk_path_closure']
    out['stability_support'] = out['counter_evidence']
    out['neighborhood_exposure'] = out['neighbor_exposure']
    out['susceptibility_consistency_norm'] = out['risk_closure_norm']
    out['stability_support_norm'] = out['counter_evidence_norm']
    out['neighborhood_exposure_norm'] = out['neighbor_exposure_norm']
    out['non_landslide_reliability_score'] = out['negative_reliability']
    if fit_stats or 'category_thresholds' not in type2_model:
        type2_model['category_thresholds'] = {'risk_low_q': safe_quantile(out['risk_closure_norm'], config.KG_RISK_LOW_Q, default=config.KG_RISK_LOW_Q), 'counter_high_q': safe_quantile(out['counter_evidence_norm'], config.KG_COUNTER_HIGH_Q, default=config.KG_COUNTER_HIGH_Q), 'exposure_low_q': safe_quantile(out['neighbor_exposure_norm'], config.KG_EXPOSURE_LOW_Q, default=config.KG_EXPOSURE_LOW_Q), 'risk_low_quantile': config.KG_RISK_LOW_Q, 'counter_high_quantile': config.KG_COUNTER_HIGH_Q, 'exposure_low_quantile': config.KG_EXPOSURE_LOW_Q}
    out = assign_kg_sample_category(out, type2_model['category_thresholds'])
    out['candidate_scope'] = out.get('candidate_scope', 'global_safe_pool')
    return out

def assign_kg_sample_category(df, thresholds):
    out = df.copy()
    risk_low = float(thresholds.get('risk_low_q', config.KG_RISK_LOW_Q))
    counter_high = float(thresholds.get('counter_high_q', config.KG_COUNTER_HIGH_Q))
    exposure_low = float(thresholds.get('exposure_low_q', config.KG_EXPOSURE_LOW_Q))
    risk_value = pd.to_numeric(out['risk_closure_norm'], errors='coerce')
    counter_value = pd.to_numeric(out['counter_evidence_norm'], errors='coerce')
    exposure_value = pd.to_numeric(out['neighbor_exposure_norm'], errors='coerce')
    risk_pass = risk_value <= risk_low
    counter_pass = counter_value >= counter_high
    exposure_pass = exposure_value <= exposure_low
    rn_mask = risk_pass
    out['risk_threshold_pass'] = risk_pass.astype(bool)
    out['gate_r_threshold_pass'] = risk_pass.astype(bool)
    out['counter_threshold_pass'] = counter_pass.astype(bool)
    out['exposure_threshold_pass'] = exposure_pass.astype(bool)
    out['full_hard_threshold_pass'] = out['risk_threshold_pass'] & out['counter_threshold_pass'] & out['exposure_threshold_pass']
    out['gate_r_threshold'] = float(risk_low)
    out['gate_r_quantile'] = float(config.KG_RISK_LOW_Q)
    out['kg_sample_category'] = 'KG_UN'
    out.loc[rn_mask, 'kg_sample_category'] = 'KG_ReliableNegative'
    out['sample_weight'] = 0.0
    out.loc[rn_mask, 'sample_weight'] = 1.0
    out['score'] = out['negative_reliability']
    out['kg_decision_rule'] = config.GATER_GATE_RULE
    if config.ENABLE_GATER_HARD_GATE:
        out['kg_decision_reason'] = 'risk_le_train_q'
        out.loc[~rn_mask, 'kg_decision_reason'] = 'risk_gt_train_q'
    else:
        out['kg_decision_reason'] = 'nogate_valid_global_safe_candidate'
        out.loc[~rn_mask, 'kg_decision_reason'] = 'risk_missing'
    out['gate_r_rule'] = config.GATER_GATE_RULE
    out['gate_r_score_formula'] = config.GATER_SCORE_FORMULA
    return out

def build_global_type2_candidate_pool(safe_pool_df, dataset_name):
    if safe_pool_df is None or len(safe_pool_df) == 0:
        return pd.DataFrame()
    out = safe_pool_df.copy().drop_duplicates(subset=[UNIQUE_ID_COL]).reset_index(drop=True)
    out[UNIQUE_ID_COL] = out[UNIQUE_ID_COL].apply(clean_id)
    out = out[out[UNIQUE_ID_COL] != ''].copy().reset_index(drop=True)
    out[config.STRATUM_COL] = '__GLOBAL__'
    out[config.DATASET_COL] = str(dataset_name)
    out['candidate_scope'] = 'global_safe_pool'
    out['source_pos_rowid'] = -1
    out['source_pos_grid'] = ''
    return out

def build_train_type2_models(train_pos_df, safe_pool_df, grid_lookup_df, structures, attr_stats_df):
    grid_attrs = structures['grid_attrs']
    attr_grids = structures['attr_grids']
    train_pos_uris = sorted(set(positive_grid_uris(train_pos_df)))
    safe_candidate_uris = sorted(set(candidate_grid_uris_from_df(safe_pool_df)))
    (attr_evidence_df, attr_iv_map) = compute_attribute_evidence_weights(train_pos_gids=train_pos_uris, candidate_gids=safe_candidate_uris, grid_attrs=grid_attrs, attr_grids=attr_grids)
    (pair_evidence_df, pair_iv_map) = compute_pair_evidence_weights(train_pos_gids=train_pos_uris, candidate_gids=safe_candidate_uris, grid_attrs=grid_attrs, min_count=5)
    risk_closure_all = {g_uri: compute_risk_path_closure_uri(g_uri, grid_attrs, attr_iv_map, pair_iv_map) for g_uri in grid_attrs.keys()}
    type2_model = {'method': config.TYPE2_NEG_TYPE, 'attr_iv_map': attr_iv_map, 'pair_iv_map': pair_iv_map, 'risk_closure_all': risk_closure_all, 'attr_evidence_df': attr_evidence_df, 'pair_evidence_df': pair_evidence_df, 'neighbor_k': 2, 'neighbor_decay': 0.6, 'idf_map': build_level_idf(grid_attrs, attr_stats_df)}
    train_raw = build_global_type2_candidate_pool(safe_pool_df, 'Train')
    if len(train_raw) == 0:
        raise ValueError('训练集 Type2 全局安全候选子池为空，请检查缓冲、边界过滤或哈希划分。')
    train_enriched = enrich_candidate_pool_kg(train_raw, type2_model, structures, fit_stats=True)
    train_pass = train_enriched[train_enriched['kg_sample_category'] == 'KG_ReliableNegative'].copy().reset_index(drop=True)
    return (type2_model, train_raw, train_enriched, train_pass)
