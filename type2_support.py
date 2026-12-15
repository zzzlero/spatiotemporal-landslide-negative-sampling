from __future__ import annotations
import os
from pathlib import Path

from collections import Counter
from itertools import combinations
from math import ceil
from typing import Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple
from urllib.parse import unquote
import re
import numpy as np
import pandas as pd
MECHANISM_GROUPS: Tuple[str, ...] = ('G1_TERRAIN', 'G2_MATERIAL', 'G3_HYDRO', 'G4_HUMAN', 'G5_COVER')
CORE_GROUPS = ('G1_TERRAIN', 'G2_MATERIAL')
AMPLIFYING_GROUPS = ('G3_HYDRO', 'G4_HUMAN', 'G5_COVER')
ATTRIBUTE_NAME_TO_MECHANISM_GROUP: Mapping[str, str] = {'平均高程_等级': 'G1_TERRAIN', '平均坡度_等级': 'G1_TERRAIN', '平均坡向_等级': 'G1_TERRAIN', '地貌类型': 'G1_TERRAIN', '距断层距离_等级': 'G2_MATERIAL', '地质岩性一级分类': 'G2_MATERIAL', '土壤二级分类': 'G2_MATERIAL', 'TWI_等级': 'G3_HYDRO', '距河流距离_等级': 'G3_HYDRO', '河网密度_等级': 'G3_HYDRO', '年均降雨_等级': 'G3_HYDRO', '距道路距离_等级': 'G4_HUMAN', '土地利用类型': 'G4_HUMAN', '年平均NDVI_等级': 'G5_COVER', '植被类型': 'G5_COVER'}
MECHANISM_KEYWORDS: Mapping[str, Tuple[str, ...]] = {'G1_TERRAIN': ('平均坡度', '坡度', 'avg_slope', 'mean_slope', 'slope', '平均高程', '高程', 'avg_elevation', 'mean_elevation', 'elevation', 'altitude', '平均坡向', '坡向', 'avg_aspect', 'mean_aspect', 'aspect', '地貌类型', '地貌', 'geomorphology', 'landform', 'terrain_type'), 'G2_MATERIAL': ('地质岩性一级分类', '地质岩性', '岩性', 'geologic_lithology', 'geology', 'lithology', '土壤二级分类', '土壤', 'soil_secondary', 'soil_type', 'soil', '距断层距离', '断层', 'distance_to_fault', 'fault_distance', 'dist_fault', 'fault'), 'G3_HYDRO': ('twi', 'topographic_wetness_index', '地形湿度指数', '距河流距离', '河流', 'distance_to_river', 'river_distance', 'dist_river', 'river', '河网密度', 'drainage_density', 'river_network_density', 'stream_density', '年均降雨', '多年平均降雨', 'mean_annual_rainfall', 'annual_rainfall', 'annual_precipitation'), 'G4_HUMAN': ('距道路距离', '道路', 'distance_to_road', 'road_distance', 'dist_road', 'road', '土地利用编码', '土地利用类型', '土地利用', 'land_use_code', 'landuse_code', 'land_use', 'landuse'), 'G5_COVER': ('年平均ndvi', 'annual_mean_ndvi', 'mean_ndvi', 'ndvi', '植被类型', '植被', 'vegetation_type', 'vegetation', 'land_cover')}
EXCLUDED_ATTRIBUTE_KEYWORDS = ('行政区划', '行政编码', '省份名称', '城市名称', '区县名称', '乡镇名称', '村级名称', 'unique_id', 'grid_id', '经度', '纬度', 'longitude', 'latitude', 'dataset', 'train_split', 'valid_split', 'test_split', 'label', '有无滑坡', '样本类型', '负样本类别', 'cluster_id', 'stratum', '子区域', '滑坡类型')

def clean_id(value) -> str:
    if pd.isna(value):
        return ''
    text = str(value).replace('\ufeff', '').replace('ï»¿', '').strip()
    if not text:
        return ''
    pair = re.fullmatch('(?i)(?:grid[\\s_-]*)?(\\d+)[\\s_-]+(\\d+)', text)
    if pair:
        return f'{pair.group(1)}_{pair.group(2)}'
    text = re.sub('(?i)^grid[\\s_-]*', '', text, count=1).strip()
    try:
        numeric = float(text)
        if np.isfinite(numeric) and abs(numeric - int(numeric)) < 1e-09 and re.fullmatch('-?\\d+(?:\\.0+)?', text):
            return str(int(numeric))
    except Exception:
        pass
    return text

def _normalized_attribute_text(attribute) -> str:
    text = unquote(str(attribute)).replace('\ufeff', '').strip().lower()
    return text

def mechanism_group_for_attribute(attribute) -> Optional[str]:
    text = _normalized_attribute_text(attribute)
    if not text or any((keyword.lower() in text for keyword in EXCLUDED_ATTRIBUTE_KEYWORDS)):
        return None
    matches = []
    for (group, keywords) in MECHANISM_KEYWORDS.items():
        for keyword in sorted(keywords, key=len, reverse=True):
            if keyword.lower() in text:
                matches.append((len(keyword), group))
                break
    if not matches:
        return None
    matches.sort(key=lambda item: (-item[0], item[1]))
    return matches[0][1]

def build_attribute_group_map_from_stats(attr_stats_df: pd.DataFrame) -> Dict[str, str]:
    required = {'attribute_level_uri', 'attribute_name'}
    missing = sorted(required - set(attr_stats_df.columns))
    if missing:
        raise KeyError(f'attribute_level_stats.csv缺少字段：{missing}')
    rows = attr_stats_df[['attribute_level_uri', 'attribute_name']].copy()
    rows['attribute_level_uri'] = rows['attribute_level_uri'].astype(str).str.strip()
    rows['attribute_name'] = rows['attribute_name'].astype(str).str.strip()
    rows = rows[rows['attribute_level_uri'].ne('')].drop_duplicates('attribute_level_uri')
    mapping: Dict[str, str] = {}
    unknown_names = []
    for row in rows.itertuples(index=False):
        uri = str(row.attribute_level_uri).strip()
        name = str(row.attribute_name).strip()
        group = ATTRIBUTE_NAME_TO_MECHANISM_GROUP.get(name)
        if group is None:
            unknown_names.append(name)
            continue
        mapping[uri] = group
    if unknown_names:
        unknown = sorted(set(unknown_names))
        raise ValueError(f'attribute_level_stats.csv存在未纳入五机制组的环境字段：{unknown}。请先核对基础图谱构建字段。')
    if not mapping:
        raise ValueError('未能从attribute_level_stats.csv建立任何机制属性映射。')
    return mapping

def compute_mechanism_evidence(candidate_ids: Iterable[str], grid_id_to_uri: Callable[[str], str], grid_attrs: Mapping[str, Iterable[str]], attr_iv_map: Mapping[str, float], pair_iv_map: Mapping[Tuple[str, str], float], attribute_group_map: Optional[Mapping[str, str]]=None) -> pd.DataFrame:
    rows = []
    for raw_id in candidate_ids:
        uid = clean_id(raw_id)
        uri = grid_id_to_uri(uid)
        attrs = sorted(set(grid_attrs.get(uri, set())))
        risk = {group: 0.0 for group in MECHANISM_GROUPS}
        counter = {group: 0.0 for group in MECHANISM_GROUPS}
        mapped_attr_count = {group: 0 for group in MECHANISM_GROUPS}
        attr_groups: Dict[str, Optional[str]] = {}
        exact_group_map = attribute_group_map or {}
        for attr in attrs:
            group = exact_group_map.get(attr) or mechanism_group_for_attribute(attr)
            attr_groups[attr] = group
            if group is None:
                continue
            mapped_attr_count[group] += 1
            iv = float(attr_iv_map.get(attr, 0.0))
            if iv > 0:
                risk[group] += iv
            elif iv < 0:
                counter[group] += -iv
        for (left, right) in combinations(attrs, 2):
            key = tuple(sorted((left, right)))
            iv = float(pair_iv_map.get(key, 0.0))
            if iv == 0.0:
                continue
            groups = [g for g in {attr_groups.get(left), attr_groups.get(right)} if g is not None]
            if not groups:
                continue
            share = abs(iv) / float(len(groups))
            for group in groups:
                if iv > 0:
                    risk[group] += share
                else:
                    counter[group] += share
        row = {'unique_id': uid}
        for group in MECHANISM_GROUPS:
            row[f'{group}_risk_raw'] = float(risk[group])
            row[f'{group}_counter_raw'] = float(counter[group])
            row[f'{group}_mapped_attr_count'] = int(mapped_attr_count[group])
        rows.append(row)
    return pd.DataFrame(rows)

def _safe_quantile(series: pd.Series, q: float, default: float=0.0) -> float:
    values = pd.to_numeric(series, errors='coerce').dropna()
    if values.empty:
        return float(default)
    return float(values.quantile(float(q)))

def _fit_minmax(series: pd.Series) -> Dict[str, float]:
    values = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return {'min': 0.0, 'max': 0.0}
    return {'min': float(values.min()), 'max': float(values.max())}

def _apply_minmax(series: pd.Series, stats: Mapping[str, float], positive_constant_is_one: bool) -> pd.Series:
    values = pd.to_numeric(series, errors='coerce').fillna(0.0).astype(float)
    lower = float(stats.get('min', 0.0))
    upper = float(stats.get('max', lower))
    if upper - lower <= 1e-12:
        if positive_constant_is_one and upper > 0:
            return pd.Series(np.ones(len(values), dtype=float), index=values.index)
        return pd.Series(np.zeros(len(values), dtype=float), index=values.index)
    return ((values - lower) / (upper - lower)).clip(0.0, 1.0)

def fit_mechanism_model(train_candidates: pd.DataFrame, risk_low_q: float=0.4, counter_high_q: float=0.6, neighbor_max_q: float=0.6) -> Dict[str, object]:
    if train_candidates.empty:
        raise ValueError('Train候选池为空，无法学习机制互斥阈值。')
    model: Dict[str, object] = {'risk_low_q': float(risk_low_q), 'counter_high_q': float(counter_high_q), 'neighbor_max_q': float(neighbor_max_q), 'groups': {}}
    for group in MECHANISM_GROUPS:
        risk_col = f'{group}_risk_raw'
        counter_col = f'{group}_counter_raw'
        if risk_col not in train_candidates or counter_col not in train_candidates:
            raise KeyError(f'候选池缺少机制字段：{risk_col} 或 {counter_col}')
        risk_stats = _fit_minmax(train_candidates[risk_col])
        counter_stats = _fit_minmax(train_candidates[counter_col])
        risk_norm = _apply_minmax(train_candidates[risk_col], risk_stats, positive_constant_is_one=False)
        counter_norm = _apply_minmax(train_candidates[counter_col], counter_stats, positive_constant_is_one=True)
        model['groups'][group] = {'risk_norm': risk_stats, 'counter_norm': counter_stats, 'risk_threshold': _safe_quantile(risk_norm, risk_low_q, default=0.0), 'counter_threshold': _safe_quantile(counter_norm, counter_high_q, default=1.0)}
    neighbor = pd.to_numeric(train_candidates.get('neighbor_exposure_norm', pd.Series(0.0, index=train_candidates.index)), errors='coerce').fillna(0.0)
    model['neighbor_threshold'] = _safe_quantile(neighbor, neighbor_max_q, default=1.0)
    return model

def apply_noncompensatory_gate(candidates: pd.DataFrame, model: Mapping[str, object], min_broken_groups: int=2) -> pd.DataFrame:
    out = candidates.copy()
    broken_columns = []
    for group in MECHANISM_GROUPS:
        group_model = model['groups'][group]
        risk_col = f'{group}_risk_raw'
        counter_col = f'{group}_counter_raw'
        risk_norm_col = f'{group}_risk_norm'
        counter_norm_col = f'{group}_counter_norm'
        broken_col = f'{group}_broken'
        out[risk_norm_col] = _apply_minmax(out[risk_col], group_model['risk_norm'], positive_constant_is_one=False)
        out[counter_norm_col] = _apply_minmax(out[counter_col], group_model['counter_norm'], positive_constant_is_one=True)
        out[broken_col] = (out[risk_norm_col] <= float(group_model['risk_threshold'])) & (out[counter_norm_col] >= float(group_model['counter_threshold'])) & (pd.to_numeric(out[counter_col], errors='coerce').fillna(0.0) > 0.0)
        broken_columns.append(broken_col)
    out['broken_group_count'] = out[broken_columns].sum(axis=1).astype(int)
    out['core_break_pass'] = out[[f'{g}_broken' for g in CORE_GROUPS]].any(axis=1)
    out['amplifying_break_pass'] = out[[f'{g}_broken' for g in AMPLIFYING_GROUPS]].any(axis=1)
    neighbor = pd.to_numeric(out.get('neighbor_exposure_norm', pd.Series(0.0, index=out.index)), errors='coerce').fillna(np.inf)
    out['neighbor_gate_pass'] = neighbor <= float(model.get('neighbor_threshold', 1.0))
    out['mechanism_gate_pass'] = (out['broken_group_count'] >= int(min_broken_groups)) & out['core_break_pass'] & out['amplifying_break_pass'] & out['neighbor_gate_pass']
    signatures = []
    bottlenecks = []
    core_risk_max = []
    for (_, row) in out.iterrows():
        signature = ''.join(('1' if bool(row[f'{g}_broken']) else '0' for g in MECHANISM_GROUPS))
        signatures.append(signature)
        active_counter = [float(row[f'{g}_counter_norm']) for g in MECHANISM_GROUPS if bool(row[f'{g}_broken'])]
        bottlenecks.append(min(active_counter) if active_counter else -np.inf)
        core_risk_max.append(max((float(row[f'{g}_risk_norm']) for g in CORE_GROUPS)))
    out['mechanism_signature'] = signatures
    out['counter_bottleneck'] = bottlenecks
    out['core_risk_max'] = core_risk_max
    return out
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Dict, Iterable, Mapping, MutableMapping, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
RISK_LEVEL_LOW = 'L'
RISK_LEVEL_MEDIUM = 'M'
RISK_LEVEL_HIGH = 'H'

@dataclass(frozen=True)
class BackgroundRiskThresholds:
    risk_low: float
    risk_high: float
    counter_low_min: float
    counter_high_max: float
    neighbor_low_max: float
    neighbor_high_min: float
    low_q: float = 0.4
    high_q: float = 0.6

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        raise KeyError(f'候选表缺少字段：{column}')
    values = pd.to_numeric(frame[column], errors='coerce')
    if values.isna().any():
        raise ValueError(f'字段{column}存在无法解析或缺失值：{int(values.isna().sum())}')
    return values.astype(float)

def fit_background_risk_thresholds(candidates: pd.DataFrame, low_q: float=0.4, high_q: float=0.6) -> BackgroundRiskThresholds:
    if candidates.empty:
        raise ValueError('候选表为空，无法学习KG背景风险阈值。')
    if not 0.0 < float(low_q) < float(high_q) < 1.0:
        raise ValueError('必须满足0<low_q<high_q<1。')
    risk = _numeric(candidates, 'risk_closure_norm')
    counter = _numeric(candidates, 'counter_evidence_norm')
    neighbor = _numeric(candidates, 'neighbor_exposure_norm')
    return BackgroundRiskThresholds(risk_low=float(risk.quantile(float(low_q))), risk_high=float(risk.quantile(float(high_q))), counter_low_min=float(counter.quantile(float(low_q))), counter_high_max=float(counter.quantile(float(high_q))), neighbor_low_max=float(neighbor.quantile(float(high_q))), neighbor_high_min=float(neighbor.quantile(float(high_q))), low_q=float(low_q), high_q=float(high_q))

def assign_background_risk_levels(candidates: pd.DataFrame, thresholds: BackgroundRiskThresholds) -> pd.DataFrame:
    out = candidates.copy()
    risk = _numeric(out, 'risk_closure_norm')
    counter = _numeric(out, 'counter_evidence_norm')
    neighbor = _numeric(out, 'neighbor_exposure_norm')
    low_mask = risk.le(float(thresholds.risk_low)) & counter.ge(float(thresholds.counter_low_min)) & neighbor.le(float(thresholds.neighbor_low_max))
    high_mask = ~low_mask & risk.ge(float(thresholds.risk_high)) & (counter.le(float(thresholds.counter_high_max)) | neighbor.ge(float(thresholds.neighbor_high_min)))
    out['background_risk_level'] = np.select([low_mask, high_mask], [RISK_LEVEL_LOW, RISK_LEVEL_HIGH], default=RISK_LEVEL_MEDIUM)
    out['background_low_rule_pass'] = low_mask.astype(bool)
    out['background_high_rule_pass'] = high_mask.astype(bool)
    out['background_risk_rule'] = np.where(low_mask, 'R<=Qlow AND C>=Qlow AND NE<=Qhigh', np.where(high_mask, 'R>=Qhigh AND (C<=Qhigh OR NE>=Qhigh)', 'otherwise_medium'))
    return out

def add_spatial_blocks(candidates: pd.DataFrame, block_size_m: float=5000.0, x_col: str='x_m', y_col: str='y_m') -> pd.DataFrame:
    if float(block_size_m) <= 0:
        raise ValueError('block_size_m必须大于0。')
    out = candidates.copy()
    x = _numeric(out, x_col)
    y = _numeric(out, y_col)
    origin_x = float(x.min())
    origin_y = float(y.min())
    bx = np.floor((x - origin_x) / float(block_size_m)).astype(int)
    by = np.floor((y - origin_y) / float(block_size_m)).astype(int)
    out['spatial_block_x'] = bx
    out['spatial_block_y'] = by
    out['spatial_block'] = [f'B_{ix:04d}_{iy:04d}' for (ix, iy) in zip(bx, by)]
    out['spatial_block_size_m'] = float(block_size_m)
    return out

def add_dominant_mechanisms(candidates: pd.DataFrame, mechanism_groups: Sequence[str]) -> pd.DataFrame:
    out = candidates.copy()
    groups = tuple((str(group) for group in mechanism_groups))
    if not groups:
        raise ValueError('mechanism_groups不能为空。')
    risk_cols = [f'{group}_risk_norm' for group in groups]
    counter_cols = [f'{group}_counter_norm' for group in groups]
    missing = [col for col in risk_cols + counter_cols if col not in out.columns]
    if missing:
        raise KeyError(f'候选表缺少机制归一化字段：{missing}')
    risk_values = out[risk_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0).to_numpy(float)
    counter_values = out[counter_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0).to_numpy(float)
    out['dominant_risk_mechanism'] = [groups[int(i)] for i in np.argmax(risk_values, axis=1)]
    out['dominant_stability_mechanism'] = [groups[int(i)] for i in np.argmax(counter_values, axis=1)]
    out['dominant_risk_value'] = np.max(risk_values, axis=1)
    out['dominant_stability_value'] = np.max(counter_values, axis=1)
    return out
import argparse
from collections import OrderedDict
from datetime import timedelta
import hashlib
import json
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
from pyproj import CRS, Transformer
import spatial_support as kg_support
UNIQUE_ID_COL = 'unique_id'
TIME_COL = '滑坡发生时间'
LABEL_COL = '有无滑坡'
NEG_TYPE_COL = '负样本类别'
DATASET_COL = 'dataset'
SAMPLE_ID_COL = 'sample_id'
LON_COL = '经度'
LAT_COL = '纬度'
RAIN_COLUMNS_OFFSET = ['当日降雨'] + [f'前{i}日降雨' for i in range(1, 7)]
DEFAULT_VARIANT = 'C1_GATER_Q40_W0_TRIGGER_SAFE'
VARIANT_SPECS: Mapping[str, Mapping[str, object]] = {DEFAULT_VARIANT: {'spatial_rule': 'legacy_gate_r_w3', 'deduplicate': False, 'negative_type': 'Type2_GateR_Q40_W0_TriggerSafe'}}

def read_table(path: Path, required: Optional[Sequence[str]]=None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'文件不存在：{path}')
    suffix = path.suffix.lower()
    if suffix in {'.xlsx', '.xls'}:
        frame = pd.read_excel(path, engine='openpyxl' if suffix == '.xlsx' else None)
    else:
        errors = []
        frame = None
        for encoding in ('utf-8-sig', 'utf-8', 'gb18030', 'gbk'):
            try:
                frame = pd.read_csv(path, encoding=encoding)
                break
            except Exception as exc:
                errors.append(f'{encoding}: {exc}')
        if frame is None:
            raise ValueError(f'无法读取CSV：{path}\n' + '\n'.join(errors))
    frame.columns = [str(col).replace('\ufeff', '').replace('ï»¿', '').strip() for col in frame.columns]
    if required:
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise KeyError(f'{path}缺少字段：{missing}')
    return frame

def assemble_train_dataset(positive: pd.DataFrame, fixed_type1: pd.DataFrame, new_type2: pd.DataFrame) -> pd.DataFrame:
    n_pos = len(positive)
    if len(fixed_type1) != n_pos:
        raise ValueError(f'Type1数量必须等于Positive：Positive={n_pos}, Type1={len(fixed_type1)}')
    expected_type2 = 2 * n_pos
    if len(new_type2) != expected_type2:
        raise ValueError(f'Type2数量必须为Positive的2倍：目标={expected_type2}, 实际={len(new_type2)}')
    frame = pd.concat([positive.copy(), fixed_type1.copy(), new_type2.copy()], ignore_index=True, sort=False)
    if LABEL_COL not in frame:
        raise KeyError(f'最终Train缺少{LABEL_COL}')
    frame[LABEL_COL] = pd.to_numeric(frame[LABEL_COL], errors='raise').astype(int)
    if frame[LABEL_COL].value_counts().to_dict().get(1, 0) != n_pos:
        raise RuntimeError('最终Train正样本数量发生变化。')
    return frame

class RainfallBatchSampler:

    def __init__(self, tif_dir: Path):
        self.tif_dir = Path(tif_dir)
        self.tif_by_date = self._scan()
        self.transformers: Dict[str, Transformer] = {}

    def _scan(self) -> Dict[pd.Timestamp, Path]:
        if not self.tif_dir.exists():
            raise FileNotFoundError(f'降雨TIF目录不存在：{self.tif_dir}')
        mapping: Dict[pd.Timestamp, Path] = {}
        pattern_preferred = re.compile('_(\\d{8})_')
        pattern_fallback = re.compile('(?<!\\d)(\\d{8})(?!\\d)')
        for path in self.tif_dir.iterdir():
            if path.suffix.lower() != '.tif':
                continue
            match = pattern_preferred.search(path.name) or pattern_fallback.search(path.name)
            if not match:
                continue
            try:
                date = pd.to_datetime(match.group(1), format='%Y%m%d').normalize()
            except Exception:
                continue
            if date in mapping:
                raise RuntimeError(f'同一日期存在多个降雨TIF：{date.date()}；{mapping[date]}；{path}')
            mapping[date] = path
        if not mapping:
            raise ValueError(f'没有识别到降雨TIF：{self.tif_dir}')
        return dict(sorted(mapping.items()))

    def valid_end_dates(self, start: pd.Timestamp, end: pd.Timestamp, flood_months: Sequence[int], excluded_start: pd.Timestamp, excluded_end: pd.Timestamp) -> List[pd.Timestamp]:
        available = set(self.tif_by_date)
        dates = []
        for date in sorted(available):
            if date < start or date > end or date.month not in set(flood_months):
                continue
            if excluded_start <= date <= excluded_end:
                continue
            if all((date - timedelta(days=offset) in available for offset in range(7))):
                dates.append(date)
        if not dates:
            raise ValueError('Train历史期没有完整R7d降雨日期。')
        return dates

    def _transform_coordinates(self, src_crs, lon: np.ndarray, lat: np.ndarray) -> List[Tuple[float, float]]:
        if src_crs is None:
            return list(zip(lon.tolist(), lat.tolist()))
        crs = CRS.from_user_input(src_crs)
        if crs.to_epsg() == 4326 or crs == CRS.from_epsg(4326):
            return list(zip(lon.tolist(), lat.tolist()))
        key = crs.to_wkt()
        if key not in self.transformers:
            self.transformers[key] = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
        (x, y) = self.transformers[key].transform(lon, lat)
        return list(zip(np.asarray(x).tolist(), np.asarray(y).tolist()))

    def sample_day(self, date: pd.Timestamp, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        date = pd.Timestamp(date).normalize()
        path = self.tif_by_date.get(date)
        if path is None:
            return np.full(len(lon), np.nan, dtype=float)
        with rasterio.open(path) as src:
            coords = self._transform_coordinates(src.crs, lon, lat)
            values = np.asarray([sample[0] for sample in src.sample(coords)], dtype=float)
            if src.nodata is not None:
                values[np.isclose(values, float(src.nodata), equal_nan=True)] = np.nan
            values[~np.isfinite(values)] = np.nan
            values[values < 0] = np.nan
            return values

    def sample_r7d_cube(self, candidates: pd.DataFrame, end_dates: Sequence[pd.Timestamp]) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        lon = pd.to_numeric(candidates[LON_COL], errors='coerce').to_numpy(float)
        lat = pd.to_numeric(candidates[LAT_COL], errors='coerce').to_numpy(float)
        if not np.isfinite(lon).all() or not np.isfinite(lat).all():
            raise ValueError('候选网格存在无效经纬度，无法提取降雨。')
        n = len(candidates)
        m = len(end_dates)
        cube = np.full((n, m, 7), np.nan, dtype=np.float32)
        for (date_index, end_date) in enumerate(end_dates):
            for offset in range(7):
                cube[:, date_index, offset] = self.sample_day(pd.Timestamp(end_date) - timedelta(days=offset), lon, lat).astype(np.float32)
        r7d = np.nansum(cube, axis=2)
        complete = np.isfinite(cube).all(axis=2)
        r7d[~complete] = np.nan
        daily_by_offset = {offset: cube[:, :, offset] for offset in range(7)}
        return (r7d, daily_by_offset)

def ensure_existing_sample_rain(samples: pd.DataFrame, sampler: RainfallBatchSampler) -> pd.DataFrame:
    out = samples.copy()
    missing_columns = [column for column in RAIN_COLUMNS_OFFSET if column not in out.columns]
    existing_empty = not missing_columns and out[RAIN_COLUMNS_OFFSET].apply(pd.to_numeric, errors='coerce').notna().sum().sum() == 0
    if not missing_columns and (not existing_empty):
        return out
    lon = pd.to_numeric(out[LON_COL], errors='coerce').to_numpy(float)
    lat = pd.to_numeric(out[LAT_COL], errors='coerce').to_numpy(float)
    dates = pd.to_datetime(out[TIME_COL], errors='coerce').dt.normalize()
    for column in RAIN_COLUMNS_OFFSET:
        out[column] = np.nan
    for (date, indices) in dates.groupby(dates).groups.items():
        if pd.isna(date):
            continue
        index_array = np.asarray(list(indices), dtype=int)
        for (offset, column) in enumerate(RAIN_COLUMNS_OFFSET):
            values = sampler.sample_day(pd.Timestamp(date) - timedelta(days=offset), lon[index_array], lat[index_array])
            out.loc[index_array, column] = values
    return out

def configure_kg_support(args, output_dir: Path) -> None:
    cfg = kg_support.config
    cfg.OUTPUT_DIR = str(output_dir)
    cfg.SANMING_GRID_SHP = str(args.grid_shp)
    cfg.STATIC_FEATURES_XLSX = str(args.static_xlsx)
    cfg.RAIN_TIF_DIR = str(args.rain_tif_dir)
    cfg.EDGE_TABLE = str(args.kg_edge)
    cfg.ATTRLEVEL_STATS = str(args.kg_attr_stats)
    cfg.GLOBAL_EXCLUDE_BUFFER = float(args.buffer_m)
    cfg.PROJECT_CRS = str(args.project_crs)
    cfg.KG_RISK_LOW_Q = float(args.global_risk_low_q)
    cfg.GATER_WEIGHT_R = 0.3
    cfg.GATER_WEIGHT_C = 0.5
    cfg.GATER_WEIGHT_N = 0.2
    cfg.GATER_GATE_RULE = f'GateR: risk_closure_norm_le_TrainQ{int(args.global_risk_low_q * 100):02d}'
    cfg.GATER_SCORE_FORMULA = '0.30*(1-R)+0.50*C+0.20*(1-N)'
    cfg.TYPE2_NEG_TYPE = VARIANT_SPECS[args.variant]['negative_type']
    cfg.TYPE2_SELECTION_MODE = args.variant
    cfg.ENABLE_TYPE2_BOUNDARY_FILTER = True
    cfg.MIN_IN_CITY_AREA_RATIO_FOR_TYPE2 = 0.5
    cfg.PRINT_KG_ATTRIBUTE_FILTER_SUMMARY = False
    cfg.PRINT_KG_ATTRIBUTE_FILTER_TOP_N = 0
    output_dir.mkdir(parents=True, exist_ok=True)
    path_fields = {'KG_ATTRIBUTE_FILTER_REPORT_CSV': 'KG属性等级过滤诊断.csv', 'TYPE2_BOUNDARY_FILTER_REPORT_CSV': 'Type2_边界残片过滤统计.csv', 'TYPE2_CANDIDATE_POOL_CSV': 'Type2_候选池.csv', 'TYPE2_DIAG_CSV': 'Type2_GateR_W0指标诊断.csv', 'TYPE2_THRESHOLD_JSON': 'Type2_GateR_W0阈值与方法信息_support.json'}
    for (field, name) in path_fields.items():
        setattr(cfg, field, str(output_dir / name))
    kg_support.clean_id = clean_id

def ensure_grid_lonlat_from_geometry(grid_gdf: gpd.GeoDataFrame, centroid_crs: str) -> gpd.GeoDataFrame:
    out = grid_gdf.copy()
    if out.crs is None:
        raise ValueError('网格SHP缺少CRS。')
    projected = out.to_crs(centroid_crs)
    centroid_projected = projected.geometry.centroid
    centroid_wgs84 = gpd.GeoSeries(centroid_projected, crs=centroid_crs).to_crs('EPSG:4326')
    out[LON_COL] = centroid_wgs84.x.to_numpy()
    out[LAT_COL] = centroid_wgs84.y.to_numpy()
    return out

def load_master_positive(path: Path, grid_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    frame = read_table(path, required=[UNIQUE_ID_COL])
    frame[UNIQUE_ID_COL] = frame[UNIQUE_ID_COL].map(clean_id)
    if TIME_COL in frame:
        frame[TIME_COL] = pd.to_datetime(frame[TIME_COL], errors='coerce').dt.normalize()
    else:
        frame[TIME_COL] = pd.NaT
    coordinates = grid_gdf[[UNIQUE_ID_COL, LON_COL, LAT_COL]].drop_duplicates(UNIQUE_ID_COL)
    for column in (LON_COL, LAT_COL):
        if column not in frame:
            frame[column] = np.nan
    frame = frame.drop(columns=[LON_COL, LAT_COL], errors='ignore').merge(coordinates, on=UNIQUE_ID_COL, how='left')
    return frame.dropna(subset=[UNIQUE_ID_COL, LON_COL, LAT_COL]).copy()

def merge_grid_lookup_columns(scored: pd.DataFrame, grid_lookup: pd.DataFrame, lookup_cols: list[str]) -> pd.DataFrame:
    if UNIQUE_ID_COL not in scored.columns:
        raise KeyError(f'scored缺少主键列：{UNIQUE_ID_COL}')
    if UNIQUE_ID_COL not in grid_lookup.columns:
        raise KeyError(f'grid_lookup缺少主键列：{UNIQUE_ID_COL}')
    existing_cols = [c for c in lookup_cols if c in grid_lookup.columns]
    if UNIQUE_ID_COL not in existing_cols:
        existing_cols.insert(0, UNIQUE_ID_COL)
    lookup_merge = grid_lookup.loc[:, existing_cols].copy().reset_index(drop=True).drop_duplicates(subset=[UNIQUE_ID_COL], keep='first').reset_index(drop=True)
    left = scored.drop(columns=[c for c in existing_cols if c != UNIQUE_ID_COL], errors='ignore').copy().reset_index(drop=True)
    return left.merge(lookup_merge, on=UNIQUE_ID_COL, how='left', validate='one_to_one', sort=False)

def build_type2_rows(selected: pd.DataFrame, static_df: pd.DataFrame, variant: str) -> pd.DataFrame:
    spec = VARIANT_SPECS[variant]
    out = selected.copy()
    out[UNIQUE_ID_COL] = out[UNIQUE_ID_COL].map(clean_id)
    out[TIME_COL] = pd.to_datetime(out[TIME_COL], errors='coerce').dt.normalize()
    out[LABEL_COL] = 0
    out['样本类型'] = '负样本'
    out[NEG_TYPE_COL] = str(spec['negative_type'])
    out[DATASET_COL] = 'Train'
    out['sample_weight'] = 1.0
    out['type2_variant'] = variant
    if SAMPLE_ID_COL not in out:
        out[SAMPLE_ID_COL] = [f'Train_Type2_{idx:05d}' for idx in range(1, len(out) + 1)]
    static = static_df.copy()
    static[UNIQUE_ID_COL] = static[UNIQUE_ID_COL].map(clean_id)
    static = static.drop_duplicates(UNIQUE_ID_COL)
    duplicate_static = [column for column in static.columns if column in out.columns and column != UNIQUE_ID_COL]
    static = static.drop(columns=duplicate_static, errors='ignore')
    out = out.merge(static, on=UNIQUE_ID_COL, how='left', validate='many_to_one')
    return out
