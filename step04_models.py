from __future__ import annotations
import os
from pathlib import Path
from metrics import pr_auc

import argparse
import gc
import hashlib
import json
import math
import os
import pickle
import re
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_squared_error, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
for _thread_var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_thread_var] = '1'
warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

class CONFIG:
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = Path(os.environ.get('LANDSLIDE_PROJECT_ROOT', str(Path(__file__).resolve().parent / 'project')))
    TYPE2_ROOT = PROJECT_ROOT / '03-第二类负样本-C1_KG机制锚定双臂'
    VARIANT_NAME = 'FULL_TRAIN_KG_DOMINANT_MECHANISM_CONDITIONAL_SPATIOTEMPORAL_COUNTERFACTUAL'
    METHOD_NAME = '知识图谱引导的主导机制条件化时空反事实负样本构建方法'
    METHOD_BASE_DIR = SCRIPT_DIR / '实验结果'
    TRAIN_CSV = METHOD_BASE_DIR / '训练集_正负样本_带静态特征_带降雨.csv'
    FULL_AREA_ROOT = PROJECT_ROOT / '数据集汇总' / '全区域2022年6月连续过程数据集'
    FULL_AREA_DATASET = FULL_AREA_ROOT / 'full_area_grid_events_ml_tabular.csv'
    FULL_AREA_STATUS_PATH = FULL_AREA_ROOT / '05A_全区域2022年6月连续过程数据集构建状态.json'
    PROCESS_START_DATE = '2022-06-02'
    PROCESS_END_DATE = '2022-06-20'
    EXPECTED_PROCESS_DATES = tuple(pd.date_range(PROCESS_START_DATE, PROCESS_END_DATE, freq='D').strftime('%Y-%m-%d'))
    EXPECTED_PROCESS_DATE_COUNT = 19
    EXPECTED_POSITIVE_DATE_COUNT = 11
    EXPECTED_ZERO_POSITIVE_DATE_COUNT = 8
    EXPECTED_POSITIVE_ROW_COUNT = 37
    EXPECTED_POSITIVE_GRID_DATE_COUNT = 34
    EXPECTED_POSITIVE_GRID_COUNT = 31
    EXPECTED_FULL_AREA_GRID_COUNT = 23675
    EXPECTED_DAILY_STATS = {'2022-06-02': {'slide_count': 2, 'slide_grid_count': 2}, '2022-06-06': {'slide_count': 2, 'slide_grid_count': 2}, '2022-06-11': {'slide_count': 2, 'slide_grid_count': 2}, '2022-06-13': {'slide_count': 12, 'slide_grid_count': 10}, '2022-06-14': {'slide_count': 3, 'slide_grid_count': 2}, '2022-06-15': {'slide_count': 4, 'slide_grid_count': 4}, '2022-06-16': {'slide_count': 4, 'slide_grid_count': 4}, '2022-06-17': {'slide_count': 2, 'slide_grid_count': 2}, '2022-06-18': {'slide_count': 3, 'slide_grid_count': 3}, '2022-06-19': {'slide_count': 2, 'slide_grid_count': 2}, '2022-06-20': {'slide_count': 1, 'slide_grid_count': 1}}
    OUTPUT_ROOT = METHOD_BASE_DIR / 'multi_model_eval_20220602_20220620_continuous_process'
    PROCESSED_DATA_PATHS = {'structured': METHOD_BASE_DIR / 'processed_data_structured.pkl'}
    MODEL_SELECTION_PROTOCOL = 'structured'
    MODEL_SELECTION_PRIMARY_METRIC = 'PR_AUC'
    SAMPLE_THRESHOLD_MODE = 'fixed'
    SAMPLE_THRESHOLD_SELECTION_PROTOCOL = 'none'
    TABULAR_MODELS_TO_RUN = ['LR', 'RF', 'XGBoost', 'GradientBoosting', 'LightGBM']
    FORCE_RETRAIN = True
    CONTINUE_ON_ERROR = True
    SAVE_PER_MODEL_PROBABILITIES = True
    ID_COL = 'unique_id'
    FULL_DATE_COL = 'event_date'
    FULL_SLIDE_LABEL_COL = 'event_slide_label'
    FULL_SLIDE_COUNT_COL = 'event_slide_count'
    GRID_AREA_COL = 'grid_area_m2'
    RAIN_SEQ_COLS_7 = ['前6日降雨', '前5日降雨', '前4日降雨', '前3日降雨', '前2日降雨', '前1日降雨', '当日降雨']
    RAIN_SEQ_COLS_8 = ['前7日降雨', '前6日降雨', '前5日降雨', '前4日降雨', '前3日降雨', '前2日降雨', '前1日降雨', '当日降雨']
    STATIC_NUM_COLS = ['年平均NDVI', 'TWI', '平均高程', '平均坡度', '距河流距离', '距道路距离', '距断层距离', '河网密度', '年均降雨']
    STATIC_CAT_COLS = ['地貌类型', '土地利用编码', '土壤二级分类编码', '地质岩性一级分类编码', '植被类型', '平均坡向_等级']
    GRID_AREA_IS_REAL_M2 = None
    TOP_AREA_RATIOS = [0.01, 0.03, 0.05, 0.1, 0.2]
    TARGET_PODS = [0.7, 0.8, 1.0]
    RANDOM_STATE = 2024
    TRAIN_SAMPLE_WEIGHT_CSV: Optional[Path] = None
    N_JOBS = 1
    RF_N_ESTIMATORS = 500
    XGB_N_ESTIMATORS = 600
    LGBM_N_ESTIMATORS = 800
    PREDICT_BATCH_SIZE = 50000
    ROUND_DIGITS = 4
    USE_CLASS_BALANCING = False
    SAMPLE_CLASSIFICATION_THRESHOLD = 0.5

def _split_model_names(value: Optional[str], defaults: Sequence[str]) -> List[str]:
    if value is None or str(value).strip() == '':
        return list(defaults)
    names = [item.strip() for item in str(value).split(',') if item.strip()]
    unknown = sorted(set(names) - set(defaults))
    if unknown:
        raise ValueError(f'未知模型名称：{unknown}；允许={list(defaults)}')
    return names
TRAIN_FILENAME = '训练集_正负样本_带静态特征_带降雨.csv'
AUTO_IDENTITY_VALUES = {'', 'auto', 'AUTO', 'none', 'None'}

def resolve_method_base_dir(value: Optional[Path]) -> Path:
    requested = Path(value) if value is not None else CONFIG.SCRIPT_DIR / '实验结果'
    requested = requested.expanduser()
    candidates = [requested, requested / '实验结果']
    checked: List[Path] = []
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in checked:
            continue
        checked.append(candidate)
        if (candidate / TRAIN_FILENAME).is_file():
            return candidate
    raise FileNotFoundError('未找到实验Train。--base-dir可指向实验目录或其‘实验结果’目录；已检查：\n' + '\n'.join((str(path / TRAIN_FILENAME) for path in checked)))

def _unique_nonempty(frame: pd.DataFrame, columns: Sequence[str], mask: Optional[pd.Series]=None, strict: bool=True) -> Tuple[str, str]:
    for column in columns:
        if column not in frame.columns:
            continue
        values = frame[column]
        if mask is not None:
            values = values.loc[mask]
        unique = sorted({str(value).strip() for value in values.fillna('').tolist() if str(value).strip() not in {'', 'nan', 'None', 'NaN'}})
        if len(unique) > 1:
            if strict:
                raise ValueError(f'Train中{column}存在多个实验身份：{unique}')
            continue
        if len(unique) == 1:
            return (unique[0], column)
    return ('', '')

def detect_experiment_identity(frame: pd.DataFrame) -> Dict[str, str]:
    if '有无滑坡' not in frame.columns or '负样本类别' not in frame.columns:
        raise KeyError('Train缺少身份识别字段：有无滑坡或负样本类别')
    label = pd.to_numeric(frame['有无滑坡'], errors='coerce')
    neg_type = frame['负样本类别'].fillna('').astype(str).str.strip()
    type2_variant = frame['type2_variant'].fillna('').astype(str).str.strip() if 'type2_variant' in frame.columns else pd.Series('', index=frame.index)
    type2_mask = label.eq(0) & (neg_type.str.contains('Type2', case=False, regex=False) | type2_variant.ne(''))
    (variant, variant_source) = _unique_nonempty(frame, ('final_method_variant', 'variant', 'type2_variant'), mask=None, strict=False)
    (method_name, method_source) = _unique_nonempty(frame, ('final_method_name', 'method_name'), mask=None, strict=False)
    (type2_component_variant, type2_component_variant_source) = _unique_nonempty(frame, ('type2_variant',), mask=type2_mask, strict=False)
    (type2_component_name, type2_component_name_source) = _unique_nonempty(frame, ('method_name',), mask=type2_mask, strict=False)
    if type2_component_variant:
        variant = type2_component_variant
        variant_source = type2_component_variant_source
    return {'variant': variant, 'variant_source': variant_source, 'method_name': method_name, 'method_name_source': method_source, 'type2_component_variant': type2_component_variant, 'type2_component_variant_source': type2_component_variant_source, 'type2_component_name': type2_component_name, 'type2_component_name_source': type2_component_name_source}

def _is_auto_identity(value: Optional[str]) -> bool:
    return value is None or str(value).strip() in AUTO_IDENTITY_VALUES

def resolve_requested_identity(detected: Dict[str, str], requested_variant: Optional[str], requested_method_name: Optional[str], fallback_method_name: str) -> Dict[str, str]:
    detected_variant = str(detected.get('variant', '')).strip()
    if _is_auto_identity(requested_variant):
        variant = detected_variant
        variant_mode = 'auto_detected' if variant else 'auto_fallback'
    else:
        variant = str(requested_variant).strip()
        variant_mode = 'explicit'
        if detected_variant and variant != detected_variant:
            raise ValueError(f'Type2变体身份不一致：Train={detected_variant}, --variant={variant}')
    detected_method = str(detected.get('method_name', '')).strip()
    if _is_auto_identity(requested_method_name):
        method_name = detected_method or str(fallback_method_name).strip()
        method_mode = 'auto_detected' if detected_method else 'directory_fallback'
    else:
        method_name = str(requested_method_name).strip()
        method_mode = 'explicit_label'
    if not method_name:
        method_name = '未命名实验'
    return {**detected, 'variant': variant, 'method_name': method_name, 'variant_resolution_mode': variant_mode, 'method_name_resolution_mode': method_mode}

def configure_runtime(args: argparse.Namespace) -> None:
    base_dir = resolve_method_base_dir(args.base_dir)
    output_root = Path(args.output_dir).expanduser().resolve() if args.output_dir is not None else (base_dir / 'multi_model_eval_structured_20220602_20220620_continuous_process').resolve()
    CONFIG.REQUESTED_VARIANT = args.variant
    CONFIG.REQUESTED_METHOD_NAME = args.method_name
    CONFIG.RANDOM_STATE = int(args.random_state) if args.random_state is not None else 2024
    CONFIG.VARIANT_NAME = 'AUTO_PENDING'
    CONFIG.METHOD_NAME = 'AUTO_PENDING'
    CONFIG.METHOD_BASE_DIR = base_dir
    CONFIG.TRAIN_CSV = (base_dir / TRAIN_FILENAME).resolve()
    CONFIG.OUTPUT_ROOT = output_root
    CONFIG.TRAIN_SAMPLE_WEIGHT_CSV = Path(args.train_sample_weight_csv).expanduser().resolve() if args.train_sample_weight_csv is not None else None
    if CONFIG.TRAIN_SAMPLE_WEIGHT_CSV is not None and (not CONFIG.TRAIN_SAMPLE_WEIGHT_CSV.exists()):
        raise FileNotFoundError(f'训练权重文件不存在：{CONFIG.TRAIN_SAMPLE_WEIGHT_CSV}')
    if args.full_area_dataset is not None:
        CONFIG.FULL_AREA_DATASET = Path(args.full_area_dataset).expanduser().resolve()
    if args.full_area_status is not None:
        CONFIG.FULL_AREA_STATUS_PATH = Path(args.full_area_status).expanduser().resolve()
    CONFIG.PROCESSED_DATA_PATHS = {'structured': base_dir / 'processed_data_structured.pkl'}
    CONFIG.MODEL_SELECTION_PROTOCOL = 'structured'
    CONFIG.SAMPLE_THRESHOLD_MODE = 'fixed'
    CONFIG.SAMPLE_THRESHOLD_SELECTION_PROTOCOL = 'none'
    CONFIG.SAMPLE_CLASSIFICATION_THRESHOLD = float(args.fixed_sample_threshold)
    if not 0.0 < CONFIG.SAMPLE_CLASSIFICATION_THRESHOLD < 1.0:
        raise ValueError('--fixed-sample-threshold必须在(0,1)内。')
    CONFIG.CONTINUE_ON_ERROR = not bool(args.stop_on_error)
    CONFIG.TABULAR_MODELS_TO_RUN = _split_model_names(args.tabular_models, ['LR', 'RF', 'XGBoost', 'GradientBoosting', 'LightGBM'])

def read_generated_method_identity(base_dir: Path) -> Dict[str, str]:
    audit_path = Path(base_dir) / '05_方法逻辑与冻结身份审计.json'
    if not audit_path.exists():
        return {}
    with audit_path.open('r', encoding='utf-8') as handle:
        audit = json.load(handle)
    variant = str(audit.get('method_variant', '')).strip()
    method_name = str(audit.get('method_name', '')).strip()
    if not variant or not method_name:
        raise ValueError(f'方法逻辑审计缺少method_variant或method_name：{audit_path}')
    return {'variant': variant, 'variant_source': audit_path.name, 'method_name': method_name, 'method_name_source': audit_path.name}

def parse_args(argv: Optional[Sequence[str]]=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='五种分类模型的固定测试集与区域评价')
    parser.add_argument('--base-dir', type=Path, default=None, help='实验结果目录，或包含‘实验结果’子目录的实验目录；默认使用脚本所在目录/实验结果')
    parser.add_argument('--output-dir', type=Path, default=None, help='模型、指标和区域预测输出目录；默认写入base-dir下固定子目录')
    parser.add_argument('--variant', default='auto', help='默认auto，从Train的type2_variant自动识别；显式提供时仅作严格身份校验')
    parser.add_argument('--method-name', default='auto', help='默认auto，从Train自动识别；也可仅覆盖结果展示名称')
    parser.add_argument('--full-area-dataset', type=Path, default=None)
    parser.add_argument('--full-area-status', type=Path, default=None)
    parser.add_argument('--random-state', type=int, default=None, help='Random seed for model training.')
    parser.add_argument('--train-sample-weight-csv', type=Path, default=None, help='可选；含sample_id、train_sample_weight的Train-only权重表。未提供时所有训练样本等权。')
    parser.add_argument('--fixed-sample-threshold', type=float, default=0.5, help='结构化样本F1/CSI/POD/FAR固定分类阈值')
    parser.add_argument('--tabular-models', default=None, help='逗号分隔的模型名称，默认运行五种模型')
    parser.add_argument('--stop-on-error', action='store_true')
    parser.add_argument('--check-only', action='store_true', help='只完成路径、身份和数据加载审计，不训练')
    return parser.parse_args(argv)

def ensure_dir(path: Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)

def sanitize_name(name: str) -> str:
    name = str(name).strip()
    name = re.sub('[\\\\/:*?\\"<>|]+', '_', name)
    name = re.sub('\\s+', '_', name)
    return name[:160] if len(name) > 160 else name

def now_string() -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S')

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda : handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def audit_train_identity() -> Dict[str, object]:
    path = Path(CONFIG.TRAIN_CSV)
    if not path.exists():
        raise FileNotFoundError(f'缺少Train身份审计文件：{path}')
    frame = read_table_auto(path, name='当前实验Train')
    required = {'有无滑坡', '负样本类别'}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f'Train缺少身份审计字段：{missing}')
    label = pd.to_numeric(frame['有无滑坡'], errors='coerce')
    if label.isna().any() or not set(label.astype(int).unique()).issubset({0, 1}):
        raise ValueError('Train的有无滑坡字段不是完整0/1。')
    neg_type = frame['负样本类别'].fillna('').astype(str).str.strip()
    type2_variant = frame['type2_variant'].fillna('').astype(str).str.strip() if 'type2_variant' in frame.columns else pd.Series('', index=frame.index)
    positive_mask = label.eq(1)
    type2_mask = label.eq(0) & (neg_type.str.contains('Type2', case=False, regex=False) | type2_variant.ne(''))
    type1_mask = label.eq(0) & ~type2_mask
    positive_count = int(positive_mask.sum())
    type1_count = int(type1_mask.sum())
    type2_count = int(type2_mask.sum())
    if (positive_count, type1_count, type2_count) != (positive_count, positive_count, 2 * positive_count):
        raise ValueError(f'Train样本构成不是固定1:1:2：Positive:Type1:Type2={positive_count}:{type1_count}:{type2_count}')
    detected = detect_experiment_identity(frame)
    generated_identity = read_generated_method_identity(CONFIG.METHOD_BASE_DIR)
    if generated_identity:
        detected.update(generated_identity)
    fallback_method_name = CONFIG.METHOD_BASE_DIR.parent.name if CONFIG.METHOD_BASE_DIR.name == '实验结果' else CONFIG.METHOD_BASE_DIR.name
    resolved = resolve_requested_identity(detected, requested_variant=getattr(CONFIG, 'REQUESTED_VARIANT', 'auto'), requested_method_name=getattr(CONFIG, 'REQUESTED_METHOD_NAME', 'auto'), fallback_method_name=fallback_method_name)
    train_sha256 = sha256_file(path)
    CONFIG.VARIANT_NAME = resolved['variant'] or f'AUTO_{train_sha256[:12]}'
    CONFIG.METHOD_NAME = resolved['method_name']
    observed_variants = sorted(set(type2_variant.loc[type2_mask]) - {''})
    observed_types = sorted(set(neg_type.loc[type2_mask]) - {''})
    audit = {'variant': CONFIG.VARIANT_NAME, 'method_name': CONFIG.METHOD_NAME, 'variant_source': resolved.get('variant_source', ''), 'method_name_source': resolved.get('method_name_source', ''), 'variant_resolution_mode': resolved.get('variant_resolution_mode', ''), 'method_name_resolution_mode': resolved.get('method_name_resolution_mode', ''), 'variant_is_model_feature': False, 'variant_role': 'identity_audit_and_result_traceability_only', 'train_path': str(path), 'train_sha256': train_sha256, 'train_rows': int(len(frame)), 'positive_count': positive_count, 'type1_count': type1_count, 'type2_count': type2_count, 'ratio_pass': True, 'observed_type2_variants': observed_variants, 'observed_type2_negative_types': observed_types, 'type2_component_variant': resolved.get('type2_component_variant', ''), 'type2_component_variant_source': resolved.get('type2_component_variant_source', ''), 'type2_component_name': resolved.get('type2_component_name', ''), 'type2_component_name_source': resolved.get('type2_component_name_source', ''), 'generated_method_audit_used': bool(generated_identity)}
    pd.DataFrame([audit]).to_csv(CONFIG.OUTPUT_ROOT / '00A_Train变体身份与SHA256审计.csv', index=False, encoding='utf-8-sig')
    print('✅ Train构成与实验身份审计通过：')
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return audit

def set_random_seed(seed: int) -> None:
    np.random.seed(seed)

def log_table(title: str, df: pd.DataFrame, max_rows: Optional[int]=30) -> None:
    print('\n' + '=' * 120)
    print(title)
    print('=' * 120)
    if df is None or len(df) == 0:
        print('空表')
        return
    show = df.copy()
    if max_rows is not None:
        show = show.head(max_rows)
    for col in show.columns:
        if pd.api.types.is_float_dtype(show[col]):
            show[col] = show[col].round(CONFIG.ROUND_DIGITS)
    with pd.option_context('display.max_columns', 220, 'display.width', 260):
        print(show.to_string(index=False))

def audit_direct_input_paths() -> Dict[str, object]:
    rows = []
    path_items: List[Tuple[str, Path, bool]] = [('train_csv_identity', CONFIG.TRAIN_CSV, True), ('full_area_dataset', CONFIG.FULL_AREA_DATASET, True), ('full_area_status', CONFIG.FULL_AREA_STATUS_PATH, True)]
    path_items.extend([(f'processed_data_{protocol}', path, True) for (protocol, path) in CONFIG.PROCESSED_DATA_PATHS.items()])
    for (input_name, input_path, required) in path_items:
        path = Path(input_path)
        exists = path.exists()
        rows.append({'input_name': input_name, 'required': bool(required), 'path': str(path), 'exists': bool(exists), 'size_mb': round(path.stat().st_size / 1024 / 1024, 4) if exists and path.is_file() else np.nan})
    audit_df = pd.DataFrame(rows)
    print('\n' + '=' * 120)
    print('当前目录实验结果与连续过程全区域数据审计')
    print('=' * 120)
    print(f'区域预测脚本目录：{CONFIG.SCRIPT_DIR}')
    print(f'实验结果目录：{CONFIG.METHOD_BASE_DIR}')
    print(f'全区域连续过程数据：{CONFIG.FULL_AREA_DATASET}')
    print(f'输出目录：{CONFIG.OUTPUT_ROOT}')
    log_table('直接输入路径检查', audit_df, max_rows=100)
    missing_required = audit_df[audit_df['required'] & ~audit_df['exists']][['input_name', 'path']].to_dict('records')
    return {'path_mode': 'fixed_dual_public_eval_and_continuous_process', 'script_dir': str(CONFIG.SCRIPT_DIR), 'method_base_dir': str(CONFIG.METHOD_BASE_DIR), 'full_area_dataset': str(CONFIG.FULL_AREA_DATASET), 'full_area_status': str(CONFIG.FULL_AREA_STATUS_PATH), 'processed_data_paths': {key: str(value) for (key, value) in CONFIG.PROCESSED_DATA_PATHS.items()}, 'missing_required_files': missing_required, 'audit_rows': rows, 'training_script_dependency': False}

def read_table_auto(path: Path, name: str='表格') -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'{name} 不存在：{path}')
    suffix = path.suffix.lower()
    if suffix in ['.xlsx', '.xls']:
        df = pd.read_excel(path)
    elif suffix == '.parquet':
        df = pd.read_parquet(path)
    elif suffix == '.csv':
        last_error = None
        for encoding in ['utf-8-sig', 'utf-8', 'gb18030', 'gbk', 'cp936', 'latin1']:
            try:
                df = pd.read_csv(path, encoding=encoding, low_memory=False)
                break
            except Exception as error:
                last_error = error
        else:
            raise RuntimeError(f'{name} 读取失败：{path}；最后错误={repr(last_error)}')
    else:
        raise ValueError(f'不支持的文件类型：{path}')
    df.columns = [str(col).replace('\ufeff', '').replace('ï»¿', '').strip() for col in df.columns]
    print(f'✅ {name}读取成功：{path.name} | 行数={len(df)} 列数={len(df.columns)}')
    return df

def clean_id(value) -> str:
    if pd.isna(value):
        return ''
    text = str(value).replace('\ufeff', '').replace('ï»¿', '').strip()
    if text == '':
        return ''
    match = re.fullmatch('(?i)(?:grid[\\s_-]*)?(\\d+)[\\s_-]+(\\d+)', text)
    if match:
        return f'grid_{match.group(1)}_{match.group(2)}'
    text = re.sub('(?i)^grid[\\s_-]*', '', text, count=1).strip()
    return text

def safe_numeric_series(values, fill=0.0) -> pd.Series:
    return pd.to_numeric(pd.Series(values), errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(fill)

def to_numpy_array(values, dtype=np.float32) -> np.ndarray:
    if hasattr(values, 'toarray'):
        values = values.toarray()
    array = np.asarray(values)
    if dtype is not None:
        array = array.astype(dtype)
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)

def cleanup_memory() -> None:
    gc.collect()

def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(key): to_jsonable(value) for (key, value) in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(value) for value in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj

def validate_binary_labels(y, context: str) -> np.ndarray:
    array = np.asarray(y)
    if np.any(pd.isna(array)):
        raise ValueError(f'{context} 存在 NaN 标签，请先修复样本数据。')
    array = array.astype(int)
    unique_values = sorted(np.unique(array).tolist())
    if not set(unique_values).issubset({0, 1}):
        raise ValueError(f'{context} 标签不是二分类 0/1，实际 unique={unique_values}')
    if len(unique_values) < 2:
        raise ValueError(f'{context} 标签只有一个类别，无法训练/评价二分类模型：unique={unique_values}')
    return array

def load_full_area_dataset() -> pd.DataFrame:
    df = read_table_auto(CONFIG.FULL_AREA_DATASET, name='2022年6月连续过程全区域数据集')
    required_cols = [CONFIG.ID_COL, CONFIG.FULL_DATE_COL, CONFIG.FULL_SLIDE_LABEL_COL, CONFIG.FULL_SLIDE_COUNT_COL]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f'全区域数据缺少必要字段：{missing_cols}')
    df = df.copy()
    df[CONFIG.ID_COL] = df[CONFIG.ID_COL].apply(clean_id)
    if df[CONFIG.ID_COL].eq('').any():
        raise ValueError(f"全区域数据存在空unique_id，count={int(df[CONFIG.ID_COL].eq('').sum())}")
    parsed_date = pd.to_datetime(df[CONFIG.FULL_DATE_COL], errors='coerce')
    if parsed_date.isna().any():
        bad = df.loc[parsed_date.isna(), CONFIG.FULL_DATE_COL].head(20).tolist()
        raise ValueError(f'全区域事件日期存在无法解析值：{bad}')
    df[CONFIG.FULL_DATE_COL] = parsed_date.dt.strftime('%Y-%m-%d')
    actual_dates = tuple(sorted(df[CONFIG.FULL_DATE_COL].dropna().unique().tolist()))
    expected_dates = tuple(CONFIG.EXPECTED_PROCESS_DATES)
    if actual_dates != expected_dates:
        raise ValueError(f'全区域连续过程日期异常：actual={actual_dates}, expected={expected_dates}')
    duplicated_count = int(df.duplicated([CONFIG.ID_COL, CONFIG.FULL_DATE_COL]).sum())
    if duplicated_count:
        raise ValueError(f'全区域数据存在{duplicated_count}条重复Grid×Date记录。')
    df[CONFIG.FULL_SLIDE_LABEL_COL] = safe_numeric_series(df[CONFIG.FULL_SLIDE_LABEL_COL], fill=0).astype(int)
    if not set(df[CONFIG.FULL_SLIDE_LABEL_COL].unique()).issubset({0, 1}):
        raise ValueError('event_slide_label必须为0/1。')
    df[CONFIG.FULL_SLIDE_COUNT_COL] = safe_numeric_series(df[CONFIG.FULL_SLIDE_COUNT_COL], fill=0).astype(float)
    if (df[CONFIG.FULL_SLIDE_COUNT_COL] < 0).any():
        raise ValueError('event_slide_count不能为负数。')
    if CONFIG.GRID_AREA_COL not in df.columns:
        CONFIG.GRID_AREA_IS_REAL_M2 = False
        df[CONFIG.GRID_AREA_COL] = 1.0
        print('⚠️ 全区域数据缺少grid_area_m2，面积比例将按等面积网格近似。')
    else:
        CONFIG.GRID_AREA_IS_REAL_M2 = True
        df[CONFIG.GRID_AREA_COL] = safe_numeric_series(df[CONFIG.GRID_AREA_COL], fill=1.0).astype(float)
        df.loc[df[CONFIG.GRID_AREA_COL] <= 0, CONFIG.GRID_AREA_COL] = 1.0
    missing_rain_cols = [col for col in CONFIG.RAIN_SEQ_COLS_7 if col not in df.columns]
    if missing_rain_cols:
        raise KeyError(f'全区域数据缺少7日降雨字段：{missing_rain_cols}')
    if '前7日降雨' in df.columns:
        raise ValueError('全区域连续过程数据出现前7日降雨列，与05A的D0-D6严格7日口径不一致。')
    summary = df.groupby(CONFIG.FULL_DATE_COL).agg(n_grids=(CONFIG.ID_COL, 'count'), n_unique_grids=(CONFIG.ID_COL, 'nunique'), n_slide_grids=(CONFIG.FULL_SLIDE_LABEL_COL, 'sum'), n_slide_points=(CONFIG.FULL_SLIDE_COUNT_COL, 'sum')).reset_index().sort_values(CONFIG.FULL_DATE_COL).reset_index(drop=True)
    if len(summary) != CONFIG.EXPECTED_PROCESS_DATE_COUNT:
        raise ValueError(f'连续过程日期数异常：{len(summary)}!={CONFIG.EXPECTED_PROCESS_DATE_COUNT}')
    if summary['n_grids'].nunique() != 1:
        raise ValueError('连续过程每日全区域网格数量不一致：\n' + summary.to_string(index=False))
    if not (summary['n_grids'] == summary['n_unique_grids']).all():
        raise ValueError('至少一个日期存在重复unique_id：\n' + summary.to_string(index=False))
    actual_grid_count = int(summary['n_grids'].iloc[0])
    if CONFIG.EXPECTED_FULL_AREA_GRID_COUNT is not None and actual_grid_count != int(CONFIG.EXPECTED_FULL_AREA_GRID_COUNT):
        raise ValueError(f'全区域网格数异常：actual={actual_grid_count}, expected={CONFIG.EXPECTED_FULL_AREA_GRID_COUNT}')
    expected_daily_rows = []
    for event_date in CONFIG.EXPECTED_PROCESS_DATES:
        values = CONFIG.EXPECTED_DAILY_STATS.get(event_date, {'slide_count': 0, 'slide_grid_count': 0})
        expected_daily_rows.append({CONFIG.FULL_DATE_COL: event_date, 'expected_slide_points': int(values['slide_count']), 'expected_slide_grids': int(values['slide_grid_count'])})
    expected_daily = pd.DataFrame(expected_daily_rows)
    daily_check = summary.merge(expected_daily, on=CONFIG.FULL_DATE_COL, how='left', validate='one_to_one')
    mismatch = ~np.isclose(pd.to_numeric(daily_check['n_slide_points'], errors='coerce'), daily_check['expected_slide_points']) | pd.to_numeric(daily_check['n_slide_grids'], errors='coerce').astype(int).ne(daily_check['expected_slide_grids'])
    if mismatch.any():
        raise ValueError('连续过程逐日滑坡标签与05A固定统计不一致：\n' + daily_check.loc[mismatch].to_string(index=False))
    positive_date_count = int(summary['n_slide_points'].gt(0).sum())
    zero_positive_date_count = int(summary['n_slide_points'].eq(0).sum())
    positive_row_count = int(round(summary['n_slide_points'].sum()))
    positive_grid_date_count = int(round(summary['n_slide_grids'].sum()))
    positive_unique_grid_count = int(df.loc[df[CONFIG.FULL_SLIDE_LABEL_COL].eq(1), CONFIG.ID_COL].nunique())
    actual_totals = {'positive_date_count': positive_date_count, 'zero_positive_date_count': zero_positive_date_count, 'positive_row_count': positive_row_count, 'positive_grid_date_count': positive_grid_date_count, 'positive_unique_grid_count': positive_unique_grid_count}
    expected_totals = {'positive_date_count': CONFIG.EXPECTED_POSITIVE_DATE_COUNT, 'zero_positive_date_count': CONFIG.EXPECTED_ZERO_POSITIVE_DATE_COUNT, 'positive_row_count': CONFIG.EXPECTED_POSITIVE_ROW_COUNT, 'positive_grid_date_count': CONFIG.EXPECTED_POSITIVE_GRID_DATE_COUNT, 'positive_unique_grid_count': CONFIG.EXPECTED_POSITIVE_GRID_COUNT}
    if actual_totals != expected_totals:
        raise ValueError(f'连续过程正样本总量审计失败：actual={actual_totals}, expected={expected_totals}')
    if CONFIG.FULL_AREA_STATUS_PATH.exists():
        with open(CONFIG.FULL_AREA_STATUS_PATH, 'r', encoding='utf-8') as file:
            status = json.load(file)
        if not bool(status.get('ready_for_continuous_process_validation', False)):
            raise ValueError('05A状态文件未标记ready_for_continuous_process_validation=True。')
        status_dates = tuple(status.get('event_dates', []))
        if status_dates and status_dates != expected_dates:
            raise ValueError(f'05A状态文件日期与全区域数据不一致：{status_dates}')
    print('\n2022年6月连续过程全区域数据字段审计：')
    print(f'   - 数据路径：{CONFIG.FULL_AREA_DATASET}')
    print(f'   - 总行数：{len(df)}')
    print(f'   - 日期范围：{actual_dates[0]}..{actual_dates[-1]}')
    print(f'   - 连续日期数：{len(actual_dates)}')
    print(f'   - 每日网格数：{actual_grid_count}')
    print(f'   - 有滑坡日期/无滑坡日期：{positive_date_count}/{zero_positive_date_count}')
    print(f'   - 滑坡记录/Grid×Date/唯一网格：{positive_row_count}/{positive_grid_date_count}/{positive_unique_grid_count}')
    print('   - event_slide_label=0仅表示未出现在当日留出清单，不是真实负样本。')
    log_table('连续19天全区域概况', summary, max_rows=30)
    return df.reset_index(drop=True)

def load_processed_data(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'未找到 processed_data.pkl：{path}')
    with open(path, 'rb') as file:
        data = pickle.load(file)
    required_keys = ['X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test']
    missing_keys = [key for key in required_keys if key not in data]
    if missing_keys:
        raise KeyError(f'processed_data.pkl 缺少必要键：{missing_keys}')
    print(f'✅ processed_data 加载成功：{path}')
    return data

def load_structured_processed_data() -> Dict[str, dict]:
    package = load_processed_data(Path(CONFIG.PROCESSED_DATA_PATHS['structured']))
    x_train = to_numpy_array(package['X_train'], dtype=np.float32)
    y_train = validate_binary_labels(package['y_train'], 'structured y_train')
    x_val = to_numpy_array(package['X_val'], dtype=np.float32)
    y_val = validate_binary_labels(package['y_val'], 'structured y_val')
    x_test = to_numpy_array(package['X_test'], dtype=np.float32)
    y_test = validate_binary_labels(package['y_test'], 'structured y_test')
    if x_train.shape[1] != x_val.shape[1] or x_train.shape[1] != x_test.shape[1]:
        raise ValueError(f'Structured表格评价包Train/Val/Test特征维度不一致：train={x_train.shape}, val={x_val.shape}, test={x_test.shape}')
    print(f'✅ Structured表格评价包加载完成：X_train={x_train.shape}，structured_val/test={x_val.shape}/{x_test.shape}')
    return {'structured': package}

def load_optional_train_sample_weight(expected_rows: int) -> Optional[np.ndarray]:
    if CONFIG.TRAIN_SAMPLE_WEIGHT_CSV is None:
        return None
    from training_weight_core import load_aligned_train_weight_csv
    weights = load_aligned_train_weight_csv(CONFIG.METHOD_BASE_DIR, CONFIG.TRAIN_SAMPLE_WEIGHT_CSV, expected_rows=expected_rows)
    print(f'✅ 已加载Train-only样本权重：n={len(weights)}，min={weights.min():.4f}，mean={weights.mean():.4f}，max={weights.max():.4f}')
    return weights

def get_preprocessor_from_processed_data(data: dict):
    candidate_keys = ['preprocessor', 'preprocess_pipeline', 'preprocessing_pipeline', 'processor', 'transformer', 'column_transformer', 'pipeline', 'feature_pipeline']
    for key in candidate_keys:
        obj = data.get(key)
        if obj is not None and hasattr(obj, 'transform'):
            return (obj, key)
    return (None, None)

def prepare_full_area_features_for_tabular(full_df: pd.DataFrame, processed_data: dict) -> np.ndarray:
    if 'feature_cols' not in processed_data:
        raise KeyError('processed_data.pkl 缺少 feature_cols，无法转换全区域表格特征。')
    feature_cols = list(processed_data['feature_cols'])
    x_train = processed_data.get('X_train')
    processed_feature_names = processed_data.get('processed_feature_names')
    num_cols = list(processed_data.get('num_cols', []))
    cat_cols = list(processed_data.get('cat_cols', []))
    iqr_bounds = processed_data.get('iqr_bounds', {}) or {}
    train_df_for_stats = processed_data.get('train_df')
    if not num_cols:
        candidate_num_cols = CONFIG.RAIN_SEQ_COLS_7 + CONFIG.RAIN_SEQ_COLS_8 + CONFIG.STATIC_NUM_COLS
        num_cols = [col for col in feature_cols if col in candidate_num_cols]
    if not cat_cols:
        cat_cols = [col for col in feature_cols if col in CONFIG.STATIC_CAT_COLS]
    work = full_df.copy()
    missing_cols = [col for col in feature_cols if col not in work.columns]
    if missing_cols:
        print(f'⚠️ 全区域表缺少 {len(missing_cols)} 个表格原始特征列，将填充 NaN。示例：{missing_cols[:10]}')
        for col in missing_cols:
            work[col] = np.nan
    raw_x = work[feature_cols].copy()
    for col in num_cols:
        if col not in raw_x.columns:
            raw_x[col] = np.nan
        raw_x[col] = pd.to_numeric(raw_x[col], errors='coerce')
        if isinstance(train_df_for_stats, pd.DataFrame) and col in train_df_for_stats.columns:
            fill_value = pd.to_numeric(train_df_for_stats[col], errors='coerce').median()
        else:
            fill_value = raw_x[col].median()
        if pd.isna(fill_value):
            fill_value = 0.0
        raw_x[col] = raw_x[col].fillna(float(fill_value))
        if col in iqr_bounds:
            lower = iqr_bounds[col].get('lower')
            upper = iqr_bounds[col].get('upper')
            if lower is not None and upper is not None and np.isfinite(lower) and np.isfinite(upper):
                raw_x[col] = raw_x[col].clip(float(lower), float(upper))
    for col in cat_cols:
        if col not in raw_x.columns:
            raw_x[col] = np.nan
        if isinstance(train_df_for_stats, pd.DataFrame) and col in train_df_for_stats.columns:
            mode_value = train_df_for_stats[col].mode(dropna=True)
        else:
            mode_value = raw_x[col].mode(dropna=True)
        fill_value = mode_value.iloc[0] if len(mode_value) else '__MISSING__'
        raw_x[col] = raw_x[col].fillna(fill_value).astype(str).replace({'': str(fill_value), 'nan': str(fill_value), 'NaN': str(fill_value), 'None': str(fill_value), '<NA>': str(fill_value)})
    (preprocessor, preprocessor_key) = get_preprocessor_from_processed_data(processed_data)
    if preprocessor is not None:
        print(f'✅ 表格全区域转换使用 processed_data 中的预处理器：{preprocessor_key}')
        x_full = preprocessor.transform(raw_x)
        x_full = to_numpy_array(x_full, dtype=np.float32)
        if x_train is not None and hasattr(x_train, 'shape') and (x_full.shape[1] != x_train.shape[1]):
            raise RuntimeError(f'全区域表格特征维度与训练集不一致：full={x_full.shape[1]}, train={x_train.shape[1]}')
        return x_full
    if processed_feature_names is not None:
        processed_names = list(processed_feature_names)
        if all((col in work.columns for col in processed_names)):
            return work[processed_names].apply(pd.to_numeric, errors='coerce').fillna(0).values.astype(np.float32)
    if x_train is not None and hasattr(x_train, 'shape') and (x_train.shape[1] == len(feature_cols)):
        numeric_x = raw_x.copy()
        for col in numeric_x.columns:
            numeric_x[col] = pd.to_numeric(numeric_x[col], errors='coerce')
        numeric_x = numeric_x.fillna(numeric_x.median(numeric_only=True)).fillna(0)
        return numeric_x.values.astype(np.float32)
    raise RuntimeError('无法将全区域数据转换到表格模型输入空间。请检查 processed_data.pkl 是否保存 preprocessor。')

def sample_binary_metrics(y_true, probability, threshold=0.5) -> dict:
    y_true = validate_binary_labels(y_true, 'y_true')
    probability = np.asarray(probability).astype(float)
    prediction = (probability >= threshold).astype(int)
    (tn, fp, fn, tp) = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    output = {'ROC_AUC': np.nan, 'PR_AUC': np.nan, 'Accuracy': float(accuracy_score(y_true, prediction)), 'Precision': float(precision_score(y_true, prediction, zero_division=0)), 'Recall': float(recall_score(y_true, prediction, zero_division=0)), 'F1': float(f1_score(y_true, prediction, zero_division=0)), 'MSE': float(mean_squared_error(y_true, probability)), 'POD': float(recall_score(y_true, prediction, zero_division=0)), 'FAR': float(fp / (tp + fp)) if tp + fp > 0 else 0.0, 'CSI': float(tp / (tp + fp + fn)) if tp + fp + fn > 0 else 0.0, 'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn), 'threshold': float(threshold)}
    try:
        output['ROC_AUC'] = float(roc_auc_score(y_true, probability))
    except Exception:
        pass
    try:
        output['PR_AUC'] = float(pr_auc(y_true, probability))
    except Exception:
        pass
    return output

def select_sample_classification_threshold(y_true, probability) -> Tuple[float, Dict[str, object]]:
    y = validate_binary_labels(y_true, 'structured_val threshold y')
    p = np.asarray(probability, dtype=float)
    if len(y) != len(p):
        raise ValueError('结构化Val标签与概率行数不一致。')
    if not np.isfinite(p).all():
        raise ValueError('结构化Val概率包含NaN或Inf。')
    threshold = float(CONFIG.SAMPLE_CLASSIFICATION_THRESHOLD)
    metrics = sample_binary_metrics(y, p, threshold=threshold)
    return (threshold, {'threshold_source': 'predefined_fixed_probability', 'selection_protocol': 'none', 'selection_split': 'none', 'selection_metric': 'none', **metrics})

def build_sample_threshold_table(model_name: str, model_family: str, threshold: float, selection_info: Dict[str, object]) -> pd.DataFrame:
    row = {'method': CONFIG.METHOD_NAME, 'variant': CONFIG.VARIANT_NAME, 'model': model_name, 'model_family': model_family, 'sample_classification_threshold': float(threshold), 'threshold_mode': CONFIG.SAMPLE_THRESHOLD_MODE, 'threshold_source': selection_info.get('threshold_source'), 'selection_protocol': selection_info.get('selection_protocol'), 'selection_split': selection_info.get('selection_split'), 'selection_metric': selection_info.get('selection_metric'), 'selection_PR_AUC': selection_info.get('PR_AUC'), 'selection_ROC_AUC': selection_info.get('ROC_AUC'), 'selection_F1': selection_info.get('F1'), 'selection_CSI': selection_info.get('CSI'), 'selection_POD': selection_info.get('POD'), 'selection_FAR': selection_info.get('FAR'), 'selection_MSE': selection_info.get('MSE'), 'test_used_for_threshold_selection': False, 'regional_process_used_for_threshold_selection': False}
    return pd.DataFrame([row])

def build_sample_metric_rows(model_name: str, model_family: str, data_type: str, evaluations: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]], sample_threshold: float, sample_threshold_source: str) -> pd.DataFrame:
    rows = []
    for protocol in ['structured']:
        if protocol not in evaluations:
            raise KeyError(f'缺少样本评价协议：{protocol}')
        for split in ['val', 'test']:
            if split not in evaluations[protocol]:
                raise KeyError(f'缺少样本评价数据：{protocol}/{split}')
            (y_true, probability) = evaluations[protocol][split]
            y_true = validate_binary_labels(y_true, f'{model_name} {protocol}_{split} y')
            probability = np.asarray(probability, dtype=float)
            if len(y_true) != len(probability):
                raise ValueError(f'{model_name} {protocol}_{split}标签与概率行数不一致。')
            metrics = sample_binary_metrics(y_true, probability, threshold=float(sample_threshold))
            metrics.update({'method': CONFIG.METHOD_NAME, 'variant': CONFIG.VARIANT_NAME, 'model': model_name, 'model_family': model_family, 'data_type': data_type, 'evaluation_protocol': protocol, 'evaluation_split': split, 'sample_count': int(len(y_true)), 'positive_count': int((y_true == 1).sum()), 'negative_count': int((y_true == 0).sum()), 'probability_source': 'raw_model_probability', 'sample_classification_threshold': float(sample_threshold), 'sample_threshold_source': str(sample_threshold_source), 'sample_threshold_selection_protocol': CONFIG.SAMPLE_THRESHOLD_SELECTION_PROTOCOL, 'test_used_for_sample_threshold_selection': False, 'regional_process_used_for_sample_threshold_selection': False})
            rows.append(metrics)
    return pd.DataFrame(rows)




def build_ml_model(model_name: str) -> BaseEstimator:
    name = str(model_name)
    if name == 'LR':
        return LogisticRegression(max_iter=3000, solver='liblinear', C=1.0, penalty='l2', class_weight='balanced' if CONFIG.USE_CLASS_BALANCING else None, n_jobs=CONFIG.N_JOBS, random_state=CONFIG.RANDOM_STATE)
    if name == 'RF':
        return RandomForestClassifier(n_estimators=CONFIG.RF_N_ESTIMATORS, max_depth=None, min_samples_leaf=2, class_weight='balanced_subsample' if CONFIG.USE_CLASS_BALANCING else None, n_jobs=CONFIG.N_JOBS, random_state=CONFIG.RANDOM_STATE)
    if name == 'GradientBoosting':
        return GradientBoostingClassifier(n_estimators=300, learning_rate=0.03, max_depth=3, random_state=CONFIG.RANDOM_STATE)
    if name == 'XGBoost':
        try:
            from xgboost import XGBClassifier
        except Exception as error:
            raise ImportError('未安装 xgboost，跳过 XGBoost。') from error
        return XGBClassifier(n_estimators=CONFIG.XGB_N_ESTIMATORS, max_depth=4, learning_rate=0.03, subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0, objective='binary:logistic', eval_metric='logloss', tree_method='hist', n_jobs=CONFIG.N_JOBS, random_state=CONFIG.RANDOM_STATE)
    if name == 'LightGBM':
        try:
            from lightgbm import LGBMClassifier
        except Exception as error:
            raise ImportError('未安装 lightgbm，跳过 LightGBM。') from error
        return LGBMClassifier(n_estimators=CONFIG.LGBM_N_ESTIMATORS, learning_rate=0.03, num_leaves=31, max_depth=-1, subsample=0.85, colsample_bytree=0.85, class_weight='balanced' if CONFIG.USE_CLASS_BALANCING else None, n_jobs=CONFIG.N_JOBS, random_state=CONFIG.RANDOM_STATE, verbose=-1)
    raise ValueError(f'未知机器学习模型：{model_name}')

def predict_proba_binary(model, x, batch_size: int=CONFIG.PREDICT_BATCH_SIZE) -> np.ndarray:
    x_array = to_numpy_array(x, dtype=np.float32)
    probabilities = []
    for start in range(0, len(x_array), batch_size):
        end = min(start + batch_size, len(x_array))
        batch = x_array[start:end]
        if isinstance(model, LogisticRegression):
            coefficient = np.asarray(model.coef_, dtype=np.float64).reshape(-1)
            score = (np.asarray(batch, dtype=np.float64) * coefficient).sum(axis=1) + float(np.asarray(model.intercept_).reshape(-1)[0])
            probability = 1.0 / (1.0 + np.exp(-np.clip(score, -50.0, 50.0)))
        elif hasattr(model, 'predict_proba'):
            probability = model.predict_proba(batch)[:, 1]
        elif hasattr(model, 'decision_function'):
            score = model.decision_function(batch)
            probability = 1.0 / (1.0 + np.exp(-score))
        else:
            probability = model.predict(batch).astype(float)
        probabilities.append(np.asarray(probability, dtype=float))
    return np.concatenate(probabilities).astype(float)

def run_tabular_model(model_name: str, processed_protocols: Dict[str, dict], full_df: pd.DataFrame, out_dir: Path, train_sample_weight: Optional[np.ndarray]=None):
    base = processed_protocols['structured']
    x_train = to_numpy_array(base['X_train'], dtype=np.float32)
    y_train = validate_binary_labels(base['y_train'], f'{model_name} y_train')
    model = build_ml_model(model_name)
    print(f'🚀 [{model_name}] 表格模型训练开始：X_train={x_train.shape}')
    if train_sample_weight is None:
        model.fit(x_train, y_train)
    else:
        if len(train_sample_weight) != len(y_train):
            raise ValueError(f'{model_name}训练权重长度不匹配：weights={len(train_sample_weight)}, y_train={len(y_train)}')
        model.fit(x_train, y_train, sample_weight=train_sample_weight)
    model_dir = out_dir / 'trained_models' / sanitize_name(model_name)
    ensure_dir(model_dir)
    model_path = model_dir / f'{sanitize_name(model_name)}.joblib'
    joblib.dump(model, model_path)
    print(f'✅ [{model_name}] 模型已保存：{model_path}')
    evaluations: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    for protocol in ['structured']:
        package = processed_protocols[protocol]
        evaluations[protocol] = {}
        for split in ['val', 'test']:
            x_eval = to_numpy_array(package[f'X_{split}'], dtype=np.float32)
            y_eval = validate_binary_labels(package[f'y_{split}'], f'{model_name} {protocol}_{split}')
            probability = predict_proba_binary(model, x_eval)
            evaluations[protocol][split] = (y_eval, probability)
    (sample_threshold, threshold_selection) = select_sample_classification_threshold(*evaluations['structured']['val'])
    metrics_df = build_sample_metric_rows(model_name=model_name, model_family='MachineLearning', data_type='tabular', evaluations=evaluations, sample_threshold=sample_threshold, sample_threshold_source=str(threshold_selection['threshold_source']))
    sample_threshold_table = build_sample_threshold_table(model_name, 'MachineLearning', sample_threshold, threshold_selection)
    x_full = prepare_full_area_features_for_tabular(full_df, base)
    full_probability = predict_proba_binary(model, x_full)
    prediction_df = full_df[[CONFIG.ID_COL, CONFIG.FULL_DATE_COL, CONFIG.FULL_SLIDE_LABEL_COL, CONFIG.FULL_SLIDE_COUNT_COL, CONFIG.GRID_AREA_COL]].copy()
    prediction_df['risk_prob'] = full_probability
    threshold_table = pd.DataFrame()
    y_test, p_test = evaluations['structured']['test']
    test_frame = base['test_df']
    if len(test_frame) != len(y_test) or not np.array_equal(test_frame['有无滑坡'].to_numpy(), y_test):
        raise ValueError('Test metadata does not match the preprocessed labels.')
    if test_frame['sample_id'].isna().any() or test_frame['sample_id'].duplicated().any():
        raise ValueError('Test sample IDs must be present and unique.')
    sample_predictions = pd.DataFrame({'sample_id': test_frame['sample_id'].astype(str).to_numpy(),
                                       'y_true': y_test, 'method': CONFIG.METHOD_NAME,
                                       'model': model_name, 'probability': p_test})
    return (metrics_df, prediction_df, model_path, threshold_table, sample_threshold_table, sample_predictions)

def save_prediction_minimal(prediction_df: pd.DataFrame, model_name: str, out_dir: Path) -> Optional[Path]:
    if not CONFIG.SAVE_PER_MODEL_PROBABILITIES:
        return None
    probability_dir = out_dir / 'probabilities'
    ensure_dir(probability_dir)
    path = probability_dir / f'{sanitize_name(CONFIG.METHOD_NAME)}_{sanitize_name(model_name)}_full_area_probabilities.csv'
    prediction_df.to_csv(path, index=False, encoding='utf-8-sig')
    return path






def summarize_area_rank_details(slide_detail: pd.DataFrame, top_detail: pd.DataFrame, required_detail: pd.DataFrame, group_keys: List[str]) -> pd.DataFrame:
    if slide_detail is None or len(slide_detail) == 0:
        return pd.DataFrame()
    summary = slide_detail.groupby(group_keys, dropna=False).agg(n_slide_grids=('unique_id', 'count'), mean_slide_risk_prob=('risk_prob', 'mean'), median_slide_risk_prob=('risk_prob', 'median'), mean_rank_area_ratio=('rank_area_ratio', 'mean'), median_rank_area_ratio=('rank_area_ratio', 'median'), max_rank_area_ratio=('rank_area_ratio', 'max'), mean_rank_grid_ratio=('rank_grid_ratio', 'mean'), median_rank_grid_ratio=('rank_grid_ratio', 'median'), max_rank_grid_ratio=('rank_grid_ratio', 'max')).reset_index()
    if top_detail is not None and len(top_detail) > 0:
        top_summary = top_detail.groupby(group_keys + ['target_top_area_ratio'], dropna=False).agg(POD_by_slide_count=('POD_by_slide_count', 'mean'), POD_by_slide_grid=('POD_by_slide_grid', 'mean'), actual_top_area_ratio=('actual_top_area_ratio', 'mean')).reset_index()
        for ratio in CONFIG.TOP_AREA_RATIOS:
            part = top_summary[np.isclose(top_summary['target_top_area_ratio'], ratio)]
            if len(part) == 0:
                continue
            column_name = f'Top{int(round(ratio * 1000)) / 10:g}_POD'
            if np.isclose(ratio, 0.1):
                column_name = 'Top10_POD'
            elif np.isclose(ratio, 0.2):
                column_name = 'Top20_POD'
            elif np.isclose(ratio, 0.3):
                column_name = 'Top30_POD'
            summary = summary.merge(part[group_keys + ['POD_by_slide_count']].rename(columns={'POD_by_slide_count': column_name}), on=group_keys, how='left')
    if required_detail is not None and len(required_detail) > 0:
        required_summary = required_detail.groupby(group_keys + ['target_POD'], dropna=False).agg(required_area_ratio=('required_area_ratio', 'mean'), required_grid_ratio=('required_grid_ratio', 'mean')).reset_index()
        for target_pod in CONFIG.TARGET_PODS:
            part = required_summary[np.isclose(required_summary['target_POD'], target_pod)]
            if len(part) == 0:
                continue
            suffix = int(round(target_pod * 100))
            summary = summary.merge(part[group_keys + ['required_area_ratio', 'required_grid_ratio']].rename(columns={'required_area_ratio': f'POD{suffix}_required_area_ratio', 'required_grid_ratio': f'POD{suffix}_required_grid_ratio'}), on=group_keys, how='left')
    return summary

def evaluate_area_rank(prediction_df: pd.DataFrame, model_name: str, out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    slide_detail_rows = []
    top_rows = []
    required_rows = []
    for (event_date, day_df) in prediction_df.groupby(CONFIG.FULL_DATE_COL):
        total_slides = float(day_df[CONFIG.FULL_SLIDE_COUNT_COL].sum())
        total_slide_grids = float((day_df[CONFIG.FULL_SLIDE_COUNT_COL] > 0).sum())
        if total_slides <= 0:
            continue
        work = day_df.sort_values('risk_prob', ascending=False).copy()
        total_area = float(work[CONFIG.GRID_AREA_COL].sum())
        work['rank_index'] = np.arange(1, len(work) + 1)
        work['cum_area'] = work[CONFIG.GRID_AREA_COL].cumsum()
        work['rank_area_ratio'] = work['cum_area'] / max(total_area, 1e-12)
        work['rank_grid_ratio'] = work['rank_index'] / max(len(work), 1)
        work['cum_slides'] = work[CONFIG.FULL_SLIDE_COUNT_COL].cumsum()
        work['cum_slide_grids'] = (work[CONFIG.FULL_SLIDE_COUNT_COL] > 0).astype(float).cumsum()
        work['cum_POD_by_slide_count'] = work['cum_slides'] / max(total_slides, 1e-12)
        work['cum_POD_by_slide_grid'] = work['cum_slide_grids'] / max(total_slide_grids, 1e-12)
        slide_rows = work[work[CONFIG.FULL_SLIDE_COUNT_COL] > 0].copy()
        for (_, row) in slide_rows.iterrows():
            slide_detail_rows.append({'method': CONFIG.METHOD_NAME, 'variant': CONFIG.VARIANT_NAME, 'model': model_name, 'event_date': event_date, 'unique_id': row.get(CONFIG.ID_COL, ''), 'slide_count': float(row[CONFIG.FULL_SLIDE_COUNT_COL]), 'risk_prob': float(row['risk_prob']), 'rank_index': int(row['rank_index']), 'rank_grid_ratio': float(row['rank_grid_ratio']), 'rank_area_ratio': float(row['rank_area_ratio'])})
        for ratio in CONFIG.TOP_AREA_RATIOS:
            selected = work[work['rank_area_ratio'] <= float(ratio)].copy()
            if len(selected) == 0 and len(work) > 0:
                selected = work.head(1).copy()
            selected_area = float(selected[CONFIG.GRID_AREA_COL].sum()) if len(selected) else 0.0
            hit_slides = float(selected[CONFIG.FULL_SLIDE_COUNT_COL].sum()) if len(selected) else 0.0
            hit_slide_grids = float((selected[CONFIG.FULL_SLIDE_COUNT_COL] > 0).sum()) if len(selected) else 0.0
            top_rows.append({'method': CONFIG.METHOD_NAME, 'variant': CONFIG.VARIANT_NAME, 'model': model_name, 'event_date': event_date, 'target_top_area_ratio': float(ratio), 'actual_top_area_ratio': selected_area / max(total_area, 1e-12), 'POD_by_slide_count': hit_slides / max(total_slides, 1e-12), 'POD_by_slide_grid': hit_slide_grids / max(total_slide_grids, 1e-12), 'hit_slides': hit_slides, 'total_slides': total_slides})
        for target_pod in CONFIG.TARGET_PODS:
            hit = work[work['cum_POD_by_slide_count'] >= float(target_pod)]
            if len(hit) == 0:
                required_area = np.nan
                required_grid = np.nan
                achieved_pod = float(work['cum_POD_by_slide_count'].iloc[-1]) if len(work) else np.nan
            else:
                hit_row = hit.iloc[0]
                required_area = float(hit_row['rank_area_ratio'])
                required_grid = float(hit_row['rank_grid_ratio'])
                achieved_pod = float(hit_row['cum_POD_by_slide_count'])
            required_rows.append({'method': CONFIG.METHOD_NAME, 'variant': CONFIG.VARIANT_NAME, 'model': model_name, 'event_date': event_date, 'target_POD': float(target_pod), 'required_area_ratio': required_area, 'required_grid_ratio': required_grid, 'achieved_POD_by_slide_count': achieved_pod})
    detail_dir = out_dir / 'area_rank_details'
    ensure_dir(detail_dir)
    slide_detail = pd.DataFrame(slide_detail_rows)
    top_detail = pd.DataFrame(top_rows)
    required_detail = pd.DataFrame(required_rows)
    slide_detail.to_csv(detail_dir / f'{sanitize_name(CONFIG.METHOD_NAME)}_{sanitize_name(model_name)}_slide_grid_rank_detail.csv', index=False, encoding='utf-8-sig')
    top_detail.to_csv(detail_dir / f'{sanitize_name(CONFIG.METHOD_NAME)}_{sanitize_name(model_name)}_top_area_detail.csv', index=False, encoding='utf-8-sig')
    required_detail.to_csv(detail_dir / f'{sanitize_name(CONFIG.METHOD_NAME)}_{sanitize_name(model_name)}_required_area_detail.csv', index=False, encoding='utf-8-sig')
    event_summary = summarize_area_rank_details(slide_detail, top_detail, required_detail, ['method', 'model', 'event_date'])
    if len(event_summary) > 0:
        event_summary = event_summary.sort_values(['event_date', 'model']).reset_index(drop=True)
    overall_summary = summarize_area_rank_details(slide_detail, top_detail, required_detail, ['method', 'model'])
    if len(overall_summary) > 0:
        overall_summary = overall_summary.sort_values(['model']).reset_index(drop=True)
    return (event_summary, overall_summary)







def spatial_area_metrics(predictions, model_name):
    from metrics import spatial_auc
    rows = []
    for date, day in predictions.groupby(CONFIG.FULL_DATE_COL):
        labels = day[CONFIG.FULL_SLIDE_LABEL_COL].to_numpy(dtype=int)
        if labels.sum() == 0:
            continue
        value = spatial_auc(day['risk_prob'].to_numpy(), day[CONFIG.GRID_AREA_COL].to_numpy(), labels)
        rows.append({'model': model_name, 'event_date': date, 'Spatial_AUC': value})
    return pd.DataFrame(rows, columns=['model', 'event_date', 'Spatial_AUC'])

def main(argv=None):
    args = parse_args(argv)
    configure_runtime(args)
    if CONFIG.OUTPUT_ROOT.exists() and any(CONFIG.OUTPUT_ROOT.iterdir()):
        raise FileExistsError('Choose an empty output directory.')
    ensure_dir(CONFIG.OUTPUT_ROOT)
    audit = audit_direct_input_paths()
    if audit['missing_required_files']:
        raise FileNotFoundError(str(audit['missing_required_files']))
    audit_train_identity()
    set_random_seed(CONFIG.RANDOM_STATE)
    processed = load_structured_processed_data()
    full = load_full_area_dataset()
    weights = load_optional_train_sample_weight(len(processed['structured']['y_train']))
    if args.check_only:
        print('Input checks completed.')
        return
    samples, daily, overall, thresholds, sample_predictions = [], [], [], [], []
    for name in CONFIG.TABULAR_MODELS_TO_RUN:
        metrics, predictions, _, _, threshold, test_predictions = run_tabular_model(
            name, processed, full, CONFIG.OUTPUT_ROOT, weights)
        sample_predictions.append(test_predictions)
        save_prediction_minimal(predictions, name, CONFIG.OUTPUT_ROOT)
        day, total = evaluate_area_rank(predictions, name, CONFIG.OUTPUT_ROOT)
        spatial = spatial_area_metrics(predictions, name)
        day = day.merge(spatial, on=['model', 'event_date'], how='left', validate='one_to_one')
        total['Spatial_AUC'] = spatial['Spatial_AUC'].mean()
        samples.append(metrics)
        daily.append(day)
        overall.append(total)
        thresholds.append(threshold)
    sample = pd.concat(samples, ignore_index=True)
    pd.concat(sample_predictions, ignore_index=True).to_csv(
        CONFIG.OUTPUT_ROOT / '02_sample_test_predictions.csv', index=False, encoding='utf-8-sig')
    sample.to_csv(CONFIG.OUTPUT_ROOT / '01A_sample_metrics_structured_long.csv', index=False, encoding='utf-8-sig')
    sample[sample['evaluation_split'].eq('test')].to_csv(
        CONFIG.OUTPUT_ROOT / '01B_sample_test_metrics_structured.csv', index=False, encoding='utf-8-sig')
    pd.concat(thresholds, ignore_index=True).to_csv(
        CONFIG.OUTPUT_ROOT / '01E_sample_classification_thresholds_fixed_0p5.csv', index=False, encoding='utf-8-sig')
    pd.concat(daily, ignore_index=True).to_csv(
        CONFIG.OUTPUT_ROOT / '03A_area_rank_positive_days.csv', index=False, encoding='utf-8-sig')
    pd.concat(overall, ignore_index=True).to_csv(
        CONFIG.OUTPUT_ROOT / '03B_area_rank_process_summary.csv', index=False, encoding='utf-8-sig')

if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'\n程序执行失败：{error}')
        traceback.print_exc()
        raise
