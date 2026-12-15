from __future__ import annotations
import os
from pathlib import Path

import argparse
import hashlib
import json
import os
import pickle
import re
import shutil
import traceback
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
warnings.filterwarnings('ignore')

class Config:

    def __init__(self, base_dir: Optional[Path]=None, save_complete_tables: bool=True) -> None:
        script_dir = Path(__file__).resolve().parent
        self.base_dir = Path(base_dir) if base_dir is not None else script_dir / '实验结果'
        self.save_dir = self.base_dir
        self.save_complete_tables = bool(save_complete_tables)
        self.input_paths: Dict[str, Path] = {'train': self.base_dir / '训练集_正负样本_带静态特征_带降雨.csv', 'structured_val': self.base_dir / '结构化公共验证集_固定_带降雨.csv', 'structured_test': self.base_dir / '结构化公共测试集_固定_带降雨.csv'}
UNIQUE_ID_COL = 'unique_id'
TIME_COL = '滑坡发生时间'
TARGET_COL = '有无滑坡'
DATASET_COL = 'dataset'
SAMPLE_ID_COL = 'sample_id'
RAIN_SEQ_COLS = ['前6日降雨', '前5日降雨', '前4日降雨', '前3日降雨', '前2日降雨', '前1日降雨', '当日降雨']
RAIN_RELATIVE_DAYS = np.array([-6, -5, -4, -3, -2, -1, 0], dtype=np.float32)
STATIC_NUM_COLS = ['年平均NDVI', 'TWI', '平均高程', '平均坡度', '距河流距离', '距道路距离', '距断层距离', '河网密度', '年均降雨']
STATIC_CAT_COLS = ['地貌类型', '土地利用编码', '土壤二级分类编码', '地质岩性一级分类编码', '植被类型', '平均坡向_等级']
USE_FEATURE_COLS = RAIN_SEQ_COLS + STATIC_NUM_COLS + STATIC_CAT_COLS
RAIN_TIME_STEPS = len(RAIN_SEQ_COLS)
ENABLE_IQR_CLIP_FOR_TABULAR = False
DATASET_SPECS = {'train': {'role': 'train', 'protocol': 'train'}, 'structured_val': {'role': 'val', 'protocol': 'structured'}, 'structured_test': {'role': 'test', 'protocol': 'structured'}}

def print_header(title: str) -> None:
    line = '=' * 110
    print(f'\n{line}\n{title}\n{line}')

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda : handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def make_onehot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore', sparse=False)

def get_onehot_feature_names(encoder: OneHotEncoder, cat_cols: Sequence[str]) -> List[str]:
    if not cat_cols:
        return []
    try:
        return list(encoder.get_feature_names_out(list(cat_cols)))
    except Exception:
        names: List[str] = []
        for (col, categories) in zip(cat_cols, encoder.categories_):
            names.extend([f'{col}_{category}' for category in categories])
        return names

def clean_id(value) -> str:
    if pd.isna(value):
        return ''
    text = str(value).replace('\ufeff', '').replace('ï»¿', '').strip()
    if text == '':
        return ''
    match = re.fullmatch('(?i)(?:grid[\\s_-]*)?(\\d+)[\\s_-]+(\\d+)', text)
    if match:
        return f'{match.group(1)}_{match.group(2)}'
    text = re.sub('(?i)^grid[\\s_-]*', '', text, count=1).strip()
    try:
        numeric = float(text)
        if np.isfinite(numeric) and abs(numeric - int(numeric)) < 1e-09 and re.fullmatch('-?\\d+(?:\\.0+)?', text):
            text = str(int(numeric))
    except Exception:
        pass
    return text

def normalize_date(value) -> pd.Timestamp:
    parsed = pd.to_datetime(value, errors='coerce')
    if pd.isna(parsed):
        return pd.NaT
    return pd.Timestamp(parsed).normalize()

def read_table_auto(path: Path, label: str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        xlsx = path.with_suffix('.xlsx')
        if xlsx.exists():
            path = xlsx
        else:
            raise FileNotFoundError(f'{label}不存在：{path}')
    suffix = path.suffix.lower()
    if suffix in {'.xlsx', '.xls'}:
        frame = pd.read_excel(path)
        print(f'读取：{label} | {path.name} | rows={len(frame)} cols={len(frame.columns)}')
    elif suffix == '.csv':
        frame = None
        last_error: Optional[Exception] = None
        for encoding in ('utf-8-sig', 'utf-8', 'gb18030', 'gbk', 'cp936'):
            try:
                frame = pd.read_csv(path, encoding=encoding, low_memory=False)
                print(f'读取：{label} | {path.name} | encoding={encoding} | rows={len(frame)} cols={len(frame.columns)}')
                break
            except UnicodeDecodeError as error:
                last_error = error
        if frame is None:
            raise RuntimeError(f'读取失败：{path} | {last_error}')
    else:
        raise ValueError(f'不支持的表格格式：{path}')
    frame.columns = [str(c).replace('\ufeff', '').replace('ï»¿', '').strip() for c in frame.columns]
    return frame

def validate_binary_target(frame: pd.DataFrame, label: str) -> pd.Series:
    if TARGET_COL not in frame.columns:
        raise KeyError(f'{label}缺少标签列：{TARGET_COL}')
    numeric = pd.to_numeric(frame[TARGET_COL], errors='coerce')
    invalid = numeric.isna() | ~numeric.isin([0, 1])
    if invalid.any():
        raise ValueError(f'{label}存在非法标签，rows={int(invalid.sum())}')
    y = numeric.astype(np.int64)
    if y.nunique() < 2:
        raise ValueError(f'{label}只包含一个类别：{sorted(y.unique().tolist())}')
    return y

def generate_sample_id(dataset_key: str, row_index: int, uid: str, date: pd.Timestamp) -> str:
    safe_uid = str(uid).replace('/', '_sl_').replace('\\', '_bs_')
    return f"{dataset_key}_{row_index:06d}_U{safe_uid}_{pd.Timestamp(date).strftime('%Y%m%d')}"

def ensure_sample_id(frame: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    out = frame.copy()
    if SAMPLE_ID_COL not in out.columns:
        out[SAMPLE_ID_COL] = ''
    values = out[SAMPLE_ID_COL].astype(str).str.strip()
    missing = values.isin({'', 'nan', 'None', 'NaN'})
    out.loc[~missing, SAMPLE_ID_COL] = values.loc[~missing]
    if missing.any():
        out.loc[missing, SAMPLE_ID_COL] = [generate_sample_id(dataset_key, int(index), row[UNIQUE_ID_COL], row[TIME_COL]) for (index, (_, row)) in enumerate(out.loc[missing].iterrows())]
    if out[SAMPLE_ID_COL].duplicated().any():
        out[SAMPLE_ID_COL] = [generate_sample_id(dataset_key, index, row[UNIQUE_ID_COL], row[TIME_COL]) for (index, (_, row)) in enumerate(out.iterrows())]
    return out

def prepare_frame(frame: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    required = {UNIQUE_ID_COL, TIME_COL, TARGET_COL, *USE_FEATURE_COLS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f'{dataset_key}缺少核心字段：{missing}')
    out = frame.copy()
    rain_numeric = out[RAIN_SEQ_COLS].apply(pd.to_numeric, errors='coerce')
    empty_rain_cols = [column for column in RAIN_SEQ_COLS if rain_numeric[column].notna().sum() == 0]
    if empty_rain_cols:
        raise ValueError(f'{dataset_key}降雨字段全部为空，未提取到有效降雨：{empty_rain_cols}。请先重新运行修正后的06降雨提取脚本。')
    out[UNIQUE_ID_COL] = out[UNIQUE_ID_COL].apply(clean_id)
    out[TIME_COL] = out[TIME_COL].apply(normalize_date)
    invalid = out[UNIQUE_ID_COL].eq('') | out[TIME_COL].isna()
    if invalid.any():
        raise ValueError(f'{dataset_key}存在非法ID或日期，rows={int(invalid.sum())}')
    out[TARGET_COL] = validate_binary_target(out, dataset_key).values
    out = ensure_sample_id(out, dataset_key)
    out['evaluation_protocol'] = DATASET_SPECS[dataset_key]['protocol']
    out['evaluation_role'] = DATASET_SPECS[dataset_key]['role']
    out['数据集归属'] = dataset_key
    return out.reset_index(drop=True)

def _categorical_clean(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    for column in columns:
        result[column] = frame[column].map(lambda value: np.nan if pd.isna(value) or str(value).strip() in {'', 'nan', 'None', 'NaN'} else str(value).strip())
    return result

def fit_tabular_bundle(train_df: pd.DataFrame) -> Dict[str, object]:
    numeric_cols = list(RAIN_SEQ_COLS + STATIC_NUM_COLS)
    categorical_cols = list(STATIC_CAT_COLS)
    numeric = train_df[numeric_cols].apply(pd.to_numeric, errors='coerce')
    numeric_fill_values: Dict[str, float] = {}
    for column in numeric_cols:
        value = numeric[column].median()
        numeric_fill_values[column] = float(value) if pd.notna(value) else 0.0
        numeric[column] = numeric[column].fillna(numeric_fill_values[column])
    categorical = _categorical_clean(train_df, categorical_cols)
    categorical_fill_values: Dict[str, str] = {}
    for column in categorical_cols:
        mode = categorical[column].mode(dropna=True)
        fill = str(mode.iloc[0]) if len(mode) else '__MISSING__'
        categorical_fill_values[column] = fill
        categorical[column] = categorical[column].fillna(fill).astype(str)
    train_features = pd.concat([numeric, categorical], axis=1)[USE_FEATURE_COLS]
    transformers = [('num', StandardScaler(), numeric_cols), ('cat', make_onehot_encoder(), categorical_cols)]
    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
    X_train = preprocessor.fit_transform(train_features)
    cat_encoder = preprocessor.named_transformers_['cat']
    feature_names = numeric_cols + get_onehot_feature_names(cat_encoder, categorical_cols)
    return {'preprocessor': preprocessor, 'numeric_cols': numeric_cols, 'categorical_cols': categorical_cols, 'numeric_fill_values': numeric_fill_values, 'categorical_fill_values': categorical_fill_values, 'feature_names': feature_names, 'X_train': np.asarray(X_train)}

def tabular_input_frame(frame: pd.DataFrame, bundle: Mapping[str, object]) -> pd.DataFrame:
    numeric_cols: List[str] = list(bundle['numeric_cols'])
    categorical_cols: List[str] = list(bundle['categorical_cols'])
    numeric_fill_values: Mapping[str, float] = bundle['numeric_fill_values']
    categorical_fill_values: Mapping[str, str] = bundle['categorical_fill_values']
    numeric = frame[numeric_cols].apply(pd.to_numeric, errors='coerce')
    for column in numeric_cols:
        numeric[column] = numeric[column].fillna(float(numeric_fill_values[column]))
    categorical = _categorical_clean(frame, categorical_cols)
    for column in categorical_cols:
        categorical[column] = categorical[column].fillna(str(categorical_fill_values[column])).astype(str)
    return pd.concat([numeric, categorical], axis=1)[USE_FEATURE_COLS]

def transform_tabular(frame: pd.DataFrame, bundle: Mapping[str, object]) -> np.ndarray:
    raw = tabular_input_frame(frame, bundle)
    preprocessor: ColumnTransformer = bundle['preprocessor']
    return np.asarray(preprocessor.transform(raw))



def _make_tabular_package(protocol: str, frames: Mapping[str, pd.DataFrame], tabular_bundle: Mapping[str, object]) -> Dict[str, object]:
    val_key = f'{protocol}_val'
    test_key = f'{protocol}_test'
    X_train = np.asarray(tabular_bundle['X_train'])
    return {'X_train': X_train, 'y_train': frames['train'][TARGET_COL].to_numpy(dtype=np.int64), 'X_val': transform_tabular(frames[val_key], tabular_bundle), 'y_val': frames[val_key][TARGET_COL].to_numpy(dtype=np.int64), 'X_test': transform_tabular(frames[test_key], tabular_bundle), 'y_test': frames[test_key][TARGET_COL].to_numpy(dtype=np.int64), 'feature_cols': list(USE_FEATURE_COLS), 'num_cols': list(tabular_bundle['numeric_cols']), 'cat_cols': list(tabular_bundle['categorical_cols']), 'processed_feature_names': list(tabular_bundle['feature_names']), 'preprocessor': tabular_bundle['preprocessor'], 'numeric_fill_values': tabular_bundle['numeric_fill_values'], 'categorical_fill_values': tabular_bundle['categorical_fill_values'], 'iqr_bounds': {}, 'train_df': frames['train'], 'val_df': frames[val_key], 'test_df': frames[test_key], 'evaluation_protocol': protocol, 'preprocessing_fit_scope': 'Train only'}

def build_all_preprocessed(train_df, structured_val_df, structured_test_df):
    frames = {'train': prepare_frame(train_df, 'train'),
              'structured_val': prepare_frame(structured_val_df, 'structured_val'),
              'structured_test': prepare_frame(structured_test_df, 'structured_test')}
    bundle = fit_tabular_bundle(frames['train'])
    packages = {'structured': _make_tabular_package('structured', frames, bundle)}
    quality = []
    for key, frame in frames.items():
        labels = frame[TARGET_COL].to_numpy(dtype=np.int64)
        quality.append({'dataset_key': key, 'row_count': len(frame),
                        'positive_count': int(labels.sum()),
                        'negative_count': int(len(labels) - labels.sum()),
                        'tabular_feature_dim': int(packages['structured']['X_train'].shape[1]),
                        'rain_missing_rows': int(frame[RAIN_SEQ_COLS].isna().any(axis=1).sum()),
                        'static_missing_rows': int(frame[STATIC_NUM_COLS + STATIC_CAT_COLS].isna().any(axis=1).sum())})
    return {'frames': frames, 'tabular_bundle': bundle, 'packages': packages,
            'structured_package': packages['structured'], 'quality_audit': pd.DataFrame(quality)}


def _pickle_dump(value, path: Path) -> None:
    with path.open('wb') as handle:
        pickle.dump(value, handle)

def save_sample_ids(frame: pd.DataFrame, path: Path) -> None:
    columns = [SAMPLE_ID_COL, UNIQUE_ID_COL, TIME_COL, TARGET_COL, 'evaluation_protocol', 'evaluation_role', '数据集归属']
    frame[columns].to_csv(path, index=False, encoding='utf-8-sig')

def save_complete_tables(frames: Mapping[str, pd.DataFrame], target_dir: Path) -> None:
    names = {'train': '训练集_正负样本_带静态特征.xlsx', 'structured_val': '结构化公共验证集_固定_带静态特征.xlsx', 'structured_test': '结构化公共测试集_固定_带静态特征.xlsx'}
    for (key, name) in names.items():
        frames[key].to_excel(target_dir / name, index=False)
    frames['structured_val'].to_excel(target_dir / '验证集_正负样本_带静态特征.xlsx', index=False)
    frames['structured_test'].to_excel(target_dir / '测试集_正负样本_带静态特征.xlsx', index=False)

def write_preprocessed(result, target_dir, cfg):
    target_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_complete_tables:
        save_complete_tables(result['frames'], target_dir)
    package = result['packages']['structured']
    _pickle_dump(package, target_dir / 'processed_data_structured.pkl')
    _pickle_dump(package, target_dir / 'processed_data.pkl')
    joblib.dump(dict(result['tabular_bundle']), target_dir / 'tabular_preprocess_bundle.pkl')
    for key, frame in result['frames'].items():
        save_sample_ids(frame, target_dir / f'sample_ids_{key}.csv')
    train = result['frames']['train']
    if 'design_weight' in train.columns:
        from training_weight_core import align_train_sample_weights
        weights = train[['sample_id', 'design_weight']].rename(
            columns={'design_weight': 'train_sample_weight'})
        weights['train_sample_weight'] = align_train_sample_weights(
            train[['sample_id']], weights)
        weights.to_csv(target_dir / 'train_sample_weights.csv', index=False, encoding='utf-8-sig')
    result['quality_audit'].to_csv(target_dir / '结构化公共评价集_预处理质量审计.csv',
                                   index=False, encoding='utf-8-sig')


def validate_written(target_dir):
    package = joblib.load(target_dir / 'processed_data_structured.pkl')
    dimensions = [np.asarray(package[f'X_{split}']).shape[1] for split in ('train', 'val', 'test')]
    if len(set(dimensions)) != 1:
        raise RuntimeError('Feature dimensions differ across splits.')


def load_structured_frames(cfg: Config) -> Dict[str, pd.DataFrame]:
    print_header('[1/5] 读取训练集与固定验证、测试集')
    return {key: read_table_auto(path, key) for (key, path) in cfg.input_paths.items()}

def construct(cfg):
    frames = load_structured_frames(cfg)
    result = build_all_preprocessed(frames['train'], frames['structured_val'], frames['structured_test'])
    records = []
    for key, path in cfg.input_paths.items():
        actual = path if path.exists() else path.with_suffix('.xlsx')
        if not actual.exists():
            raise FileNotFoundError(actual)
        records.append({'dataset_key': key, 'size_bytes': actual.stat().st_size, 'sha256': sha256(actual)})
    result['input_hash_audit'] = pd.DataFrame(records)
    return result


def build_and_write(cfg: Config, check_only: bool=False) -> Dict[str, object]:
    result = construct(cfg)
    if check_only:
        print_header('检查完成：未写入文件')
        return result
    staging = cfg.base_dir.parent / f"{cfg.base_dir.name}__preprocess_staging_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    if staging.exists():
        raise FileExistsError(staging)
    try:
        write_preprocessed(result, staging, cfg)
        result['input_hash_audit'].to_csv(staging / '双公共评价集_预处理输入SHA256审计.csv', index=False, encoding='utf-8-sig')
        validate_written(staging)
        cfg.base_dir.mkdir(parents=True, exist_ok=True)
        paths = list(staging.iterdir())
        collisions = [cfg.base_dir / path.name for path in paths if (cfg.base_dir / path.name).exists()]
        if collisions:
            raise FileExistsError(f'Output already exists: {collisions}')
        for path in paths:
            shutil.move(str(path), str(cfg.base_dir / path.name))
        staging.rmdir()
        validate_written(cfg.base_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    print_header('预处理完成')
    print(f'输出目录：{cfg.base_dir}')
    print('processed_data_structured.pkl由唯一的Train-only预处理fit生成。')
    print('processed_data.pkl与X_*_val/test.npy继续对应Structured主协议。')
    return result

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='最终联合方法：Structured公共Val/Test的Train-only预处理')
    parser.add_argument('--base-dir', type=Path, default=None, help='默认固定为当前脚本目录/实验结果；仅在明确复现实验时手动覆盖。')
    parser.add_argument('--no-save-tables', action='store_true', help='不额外保存完整Excel查看表')
    parser.add_argument('--check-only', action='store_true', help='只在内存中构建和审计')
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    cfg = Config(base_dir=args.base_dir, save_complete_tables=not args.no_save_tables)
    build_and_write(cfg, check_only=args.check_only)
if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'\n程序执行失败：{error}')
        traceback.print_exc()
        raise
