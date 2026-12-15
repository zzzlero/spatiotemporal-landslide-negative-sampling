
"""Pure sampling primitives for published spatiotemporal control baselines."""
from __future__ import annotations

import math
import random
import re
from typing import Iterable

import numpy as np
import pandas as pd


GRID_COL = "unique_id"
TIME_COL = "滑坡发生时间"
LABEL_COL = "有无滑坡"
X_COL = "rep_x_m"
Y_COL = "rep_y_m"


class CandidatePoolError(RuntimeError):
    """Raised when a published sampling relation cannot be honoured."""


def parse_rain_date_from_filename(filename: str) -> pd.Timestamp:
    """Parse the canonical YYYYMMDD token used by the frozen daily rainfall rasters."""
    match = re.search(r"_(\d{8})_", str(filename))
    if not match:
        raise ValueError(f"rainfall filename has no YYYYMMDD token: {filename}")
    return pd.to_datetime(match.group(1), format="%Y%m%d", errors="raise").normalize()


def _normal_date(value: object) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


def _normal_pairs(values: Iterable[tuple[object, object]]) -> set[tuple[str, pd.Timestamp]]:
    return {(str(grid), _normal_date(day)) for grid, day in values}


def _required_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"{name} missing columns: {sorted(missing)}")


def _candidate_shifts(anchor_date: pd.Timestamp, available_dates: set[pd.Timestamp]) -> list[tuple[pd.Timestamp, str, int]]:
    """Enumerate published half-year LWPs, preferring the one-year backward relation."""
    offsets = (12, 6, 18, 24, 30, 36, 42, 48)
    choices: list[tuple[pd.Timestamp, str, int]] = []
    for months in offsets:
        backward = anchor_date - pd.DateOffset(months=months)
        if backward in available_dates:
            choices.append((backward, "backward", months))
    for months in offsets:
        forward = anchor_date + pd.DateOffset(months=months)
        if forward in available_dates:
            choices.append((forward, "forward_boundary_fallback", months))
    return choices


def sample_lwp_st_adapt(
    positives: pd.DataFrame,
    candidate_grids: pd.DataFrame,
    *,
    known_positive_pairs: set[tuple[str, pd.Timestamp]],
    known_positive_grids: set[str],
    public_grid_ids: set[str],
    available_dates: set[pd.Timestamp],
    seed: int,
    inner_m: float = 500.0,
    outer_m: float = 1500.0,
) -> pd.DataFrame:
    """Build one same-date ring control and two shared-LWP temporal controls per case."""
    _required_columns(positives, {GRID_COL, TIME_COL, X_COL, Y_COL}, "positives")
    _required_columns(candidate_grids, {GRID_COL, X_COL, Y_COL}, "candidate_grids")
    if not 0 <= inner_m < outer_m:
        raise ValueError("LWP annulus requires 0 <= inner_m < outer_m")

    rng = random.Random(int(seed))
    known_pairs = _normal_pairs(known_positive_pairs)
    known_grids = {str(value) for value in known_positive_grids}
    public_ids = {str(value) for value in public_grid_ids}
    dates = {_normal_date(value) for value in available_dates}
    pool = candidate_grids.copy()
    pool[GRID_COL] = pool[GRID_COL].astype(str)
    pool = pool.loc[
        ~pool[GRID_COL].isin(known_grids | public_ids)
        & pd.to_numeric(pool[X_COL], errors="coerce").notna()
        & pd.to_numeric(pool[Y_COL], errors="coerce").notna()
    ].drop_duplicates(GRID_COL, keep="first")

    rows: list[dict] = []
    for source_index, source in positives.reset_index(drop=True).iterrows():
        anchor_grid = str(source[GRID_COL])
        anchor_date = _normal_date(source[TIME_COL])
        dx = pd.to_numeric(pool[X_COL], errors="coerce") - float(source[X_COL])
        dy = pd.to_numeric(pool[Y_COL], errors="coerce") - float(source[Y_COL])
        distance = np.sqrt(dx * dx + dy * dy)
        ring = pool.loc[distance.between(inner_m, outer_m, inclusive="both")].copy()
        ring["distance_to_anchor_m"] = distance.loc[ring.index].astype(float)
        selected_choice = None
        spatial = None
        for shifted_date, direction, lwp_months in _candidate_shifts(anchor_date, dates):
            if (anchor_grid, shifted_date) in known_pairs:
                continue
            eligible = ring.loc[
                ~ring[GRID_COL].map(
                    lambda grid: (str(grid), anchor_date) in known_pairs
                    or (str(grid), shifted_date) in known_pairs
                )
            ]
            if eligible.empty:
                continue
            candidate_indices = list(eligible.index)
            rng.shuffle(candidate_indices)
            spatial = eligible.loc[candidate_indices[0]]
            selected_choice = (shifted_date, direction, lwp_months)
            break
        if spatial is None or selected_choice is None:
            raise CandidatePoolError(
                "LWP ring/LWP candidate pool insufficient: "
                f"anchor_grid={anchor_grid}, anchor_date={anchor_date.date()}"
            )
        shifted_date, direction, lwp_months = selected_choice
        spatial_grid = str(spatial[GRID_COL])
        proposed = [
            (spatial_grid, anchor_date, "LWP_SPATIAL_SAME_DATE", spatial.to_dict()),
            (anchor_grid, shifted_date, "LWP_ANCHOR_SHIFTED", source.to_dict()),
            (spatial_grid, shifted_date, "LWP_SPATIAL_SHIFTED", spatial.to_dict()),
        ]
        if any((grid, day) in known_pairs for grid, day, _, _ in proposed):
            raise CandidatePoolError(
                "LWP proposed controls collide after ring selection: "
                f"anchor_grid={anchor_grid}, anchor_date={anchor_date.date()}"
            )
        for grid, day, role, base in proposed:
            row = dict(base)
            row.update(
                {
                    GRID_COL: grid,
                    TIME_COL: day,
                    LABEL_COL: 0,
                    "样本类型": "负样本",
                    "负样本类别": "LWP-ST-adapt",
                    "sampling_role": role,
                    "anchor_unique_id": anchor_grid,
                    "anchor_time": anchor_date,
                    "source_positive_row_index": int(source_index),
                    "lwp_months": int(lwp_months),
                    "lwp_direction": direction if "SHIFTED" in role else "same_date",
                    "design_weight": 1.0,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _largest_remainder_quotas(total: int) -> dict[str, int]:
    ratios = {"HCS_IDS": 0.5, "HCS_HARD": 0.3, "HCS_BG": 0.2}
    raw = {key: total * value for key, value in ratios.items()}
    quotas = {key: int(math.floor(value)) for key, value in raw.items()}
    for key in sorted(raw, key=lambda item: (raw[item] - quotas[item], ratios[item]), reverse=True):
        if sum(quotas.values()) >= total:
            break
        quotas[key] += 1
    return quotas


def _weighted_sample(frame: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n <= 0:
        return frame.iloc[:0].copy()
    if len(frame) < n:
        raise CandidatePoolError(f"HCS role pool insufficient: required={n}, available={len(frame)}")
    score = pd.to_numeric(frame.get("sampling_score", 1.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    probabilities = None if float(score.sum()) <= 0 else score.to_numpy(dtype=float) / float(score.sum())
    positions = rng.choice(len(frame), size=n, replace=False, p=probabilities)
    return frame.iloc[np.asarray(positions, dtype=int)].copy()


def reduce_hcs_native_pool(native_pool: pd.DataFrame, *, negative_budget: int, seed: int) -> pd.DataFrame:
    """Reduce the native 5:3:2 HCS pool to a common budget while preserving role proportions."""
    _required_columns(native_pool, {GRID_COL, TIME_COL, "sampling_role"}, "native_pool")
    if negative_budget <= 0:
        raise ValueError("negative_budget must be positive")
    work = native_pool.copy()
    work[GRID_COL] = work[GRID_COL].astype(str)
    work[TIME_COL] = pd.to_datetime(work[TIME_COL], errors="raise").dt.normalize()
    quotas = _largest_remainder_quotas(int(negative_budget))
    rng = np.random.default_rng(int(seed))
    selected = []
    for role in ("HCS_IDS", "HCS_HARD", "HCS_BG"):
        selected.append(_weighted_sample(work.loc[work["sampling_role"].eq(role)], quotas[role], rng))
    out = pd.concat(selected, ignore_index=True, sort=False)
    weights = {"HCS_IDS": 1.0, "HCS_HARD": 0.5, "HCS_BG": 0.75}
    out["design_weight"] = out["sampling_role"].map(weights).astype(float)
    out[LABEL_COL] = 0
    out["样本类型"] = "负样本"
    out["负样本类别"] = "HCS-adapt"
    return out


def fit_hcs_background_prior(
    grids: pd.DataFrame,
    *,
    positive_grid_ids: set[str],
    numeric_cols: tuple[str, ...],
    categorical_cols: tuple[str, ...],
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    """Fit a train-only regularised static prior used by the HCS adaptation."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    required = {GRID_COL, *numeric_cols, *categorical_cols}
    _required_columns(grids, required, "HCS prior grids")
    work = grids.copy().drop_duplicates(GRID_COL, keep="first")
    work[GRID_COL] = work[GRID_COL].astype(str)
    positive_ids = {str(value) for value in positive_grid_ids}
    labels = work[GRID_COL].isin(positive_ids).astype(int)
    if labels.sum() == 0 or labels.sum() == len(labels):
        raise ValueError("HCS prior requires both training-positive and unlabelled grids")
    numeric_pipe = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transform = ColumnTransformer(
        [
            ("numeric", numeric_pipe, list(numeric_cols)),
            ("categorical", categorical_pipe, list(categorical_cols)),
        ]
    )
    model = Pipeline(
        [
            ("transform", transform),
            (
                "model",
                LogisticRegression(
                    C=1.0,
                    penalty="l2",
                    solver="liblinear",
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=int(seed),
                ),
            ),
        ]
    )
    model.fit(work.loc[:, [*numeric_cols, *categorical_cols]], labels)
    raw = model.predict_proba(work.loc[:, [*numeric_cols, *categorical_cols]])[:, 1]
    minimum = float(np.min(raw))
    maximum = float(np.max(raw))
    scaled = np.zeros_like(raw, dtype=float) if maximum <= minimum else (raw - minimum) / (maximum - minimum)
    work["hcs_B"] = scaled
    tau1 = float(work["hcs_B"].quantile(0.50))
    tau2 = float(work["hcs_B"].quantile(0.85))
    work["hcs_level"] = np.select(
        [work["hcs_B"].le(tau1), work["hcs_B"].le(tau2)],
        ["low", "medium"],
        default="high",
    )
    audit = {
        "fit_grid_count": int(len(work)),
        "positive_grid_count": int(labels.sum()),
        "tau1_q50": tau1,
        "tau2_q85": tau2,
        "prior_model": "train-only regularised logistic proxy",
        "numeric_cols": list(numeric_cols),
        "categorical_cols": list(categorical_cols),
    }
    return work, audit


def assign_hcs_background_codes(
    grids: pd.DataFrame,
    *,
    source_columns: dict[str, str],
    quantiles: int = 5,
) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    """Discretise the four HCS matching factors on the train-domain grid distribution."""
    expected = {"g_elev", "g_plan", "g_twi", "g_road"}
    if set(source_columns) != expected:
        raise ValueError(f"HCS background code keys must be {sorted(expected)}")
    _required_columns(grids, {GRID_COL, *source_columns.values()}, "HCS background-code grids")
    out = grids.copy()
    edge_audit: dict[str, list[float]] = {}
    for target, source in source_columns.items():
        values = pd.to_numeric(out[source], errors="coerce")
        fill = float(values.median())
        filled = values.fillna(fill).to_numpy(dtype=float)
        edges = np.unique(np.quantile(filled, np.linspace(0.0, 1.0, int(quantiles) + 1)))
        if len(edges) <= 2:
            codes = np.zeros(len(out), dtype=int)
        else:
            codes = np.searchsorted(edges[1:-1], filled, side="right").astype(int)
        out[target] = codes
        edge_audit[target] = [float(value) for value in edges]
    return out, edge_audit


def _hcs_match(pool: pd.DataFrame, source: pd.Series, required: int) -> tuple[pd.DataFrame, int]:
    """Apply the published relaxation order and return the first sufficient pool."""
    plans = (
        lambda f: f["g_elev"].eq(source["g_elev"]) & f["g_twi"].eq(source["g_twi"]) & f["g_plan"].eq(source["g_plan"]) & f["g_road"].eq(source["g_road"]),
        lambda f: f["g_twi"].eq(source["g_twi"]) & f["g_plan"].eq(source["g_plan"]) & f["g_road"].eq(source["g_road"]),
        lambda f: f["g_plan"].eq(source["g_plan"]) & f["g_road"].eq(source["g_road"]),
        lambda f: f["g_plan"].sub(source["g_plan"]).abs().le(1) & f["g_road"].eq(source["g_road"]),
        lambda f: f["g_plan"].sub(source["g_plan"]).abs().le(1) & f["g_road"].sub(source["g_road"]).abs().le(1),
    )
    last = pool.iloc[:0].copy()
    for level, predicate in enumerate(plans):
        last = pool.loc[predicate(pool)].copy()
        if len(last) >= required:
            return last, level
    return last, len(plans) - 1


def _pick_rows(
    frame: pd.DataFrame,
    n: int,
    score: pd.Series,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if n <= 0 or frame.empty:
        return frame.iloc[:0].copy()
    count = min(int(n), len(frame))
    weights = pd.to_numeric(score, errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    probabilities = None if float(weights.sum()) <= 0 else weights / float(weights.sum())
    positions = rng.choice(len(frame), size=count, replace=False, p=probabilities)
    return frame.iloc[np.asarray(positions, dtype=int)].copy()


def _day_of_year_distance(left: pd.Series, target: int) -> pd.Series:
    direct = (left.astype(int) - int(target)).abs()
    return np.minimum(direct, 366 - direct)


def _seasonal_quantiles(date_r3: pd.Series, window_days: int = 15) -> pd.Series:
    series = pd.Series(pd.to_numeric(date_r3, errors="coerce").to_numpy(dtype=float), index=pd.to_datetime(date_r3.index).normalize()).dropna()
    result: dict[pd.Timestamp, float] = {}
    doys = pd.Series(series.index.dayofyear, index=series.index)
    for day, value in series.items():
        neighbours = series.loc[_day_of_year_distance(doys, day.dayofyear).le(window_days)]
        result[day] = float(neighbours.rank(method="average", pct=True).loc[day])
    return pd.Series(result, dtype=float)


def _hcs_bg_dates(
    anchor_date: pd.Timestamp,
    date_r3: pd.Series,
    seasonal_q: pd.Series,
    extreme_years: set[int],
    required: int,
) -> list[pd.Timestamp]:
    if anchor_date not in seasonal_q.index:
        return []
    index = pd.DatetimeIndex(seasonal_q.index)
    doy_distance = _day_of_year_distance(pd.Series(index.dayofyear, index=index), anchor_date.dayofyear)
    base = pd.DataFrame({"date": index, "q": seasonal_q.to_numpy(dtype=float), "doy_distance": doy_distance.to_numpy(dtype=int)})
    base = base.loc[base["date"].dt.year.ne(anchor_date.year) & ~base["date"].dt.year.isin(extreme_years) & base["doy_distance"].le(15)]
    target_q = float(seasonal_q.loc[anchor_date])
    for delta in (0.10, 0.15):
        eligible = base.loc[base["q"].sub(target_q).abs().le(delta), "date"].sort_values()
        if len(eligible) >= required:
            return [pd.Timestamp(value).normalize() for value in eligible]
    return [pd.Timestamp(value).normalize() for value in base.loc[base["q"].sub(target_q).abs().le(0.15), "date"].sort_values()]


def sample_hcs_native_pool(
    positives: pd.DataFrame,
    candidates: pd.DataFrame,
    *,
    date_r3: pd.Series,
    known_positive_pairs: set[tuple[str, pd.Timestamp]],
    seed: int,
    k_ids: int = 5,
    k_hard: int = 3,
    k_bg: int = 2,
    inner_m: float = 300.0,
    outer_m: float = 1500.0,
) -> tuple[pd.DataFrame, dict]:
    """Construct the native 5/3/2 HCS role pool before common-budget reduction."""
    required = {GRID_COL, X_COL, Y_COL, "hcs_B", "hcs_level", "g_elev", "g_plan", "g_twi", "g_road"}
    _required_columns(candidates, required, "HCS candidates")
    _required_columns(positives, {GRID_COL, TIME_COL, X_COL, Y_COL, "g_elev", "g_plan", "g_twi", "g_road"}, "HCS positives")
    rng = np.random.default_rng(int(seed))
    known = _normal_pairs(known_positive_pairs)
    pool = candidates.copy().drop_duplicates(GRID_COL, keep="first")
    pool[GRID_COL] = pool[GRID_COL].astype(str)
    pool = pool.loc[pool["hcs_level"].isin(["low", "medium"])].copy()
    seasonal_q = _seasonal_quantiles(date_r3)
    annual_max = pd.Series(date_r3).groupby(pd.to_datetime(date_r3.index).year).max()
    extreme_years = set()
    if len(annual_max) >= 10:
        threshold = float(annual_max.quantile(0.90))
        extreme_years = {int(year) for year, value in annual_max.items() if float(value) >= threshold}
    tau1 = float(pool.loc[pool["hcs_level"].eq("low"), "hcs_B"].max())
    tau2 = float(pool.loc[pool["hcs_level"].isin(["low", "medium"]), "hcs_B"].max())
    cmed = (tau1 + tau2) / 2.0
    sigma = max((tau2 - tau1) / 2.0, 1e-9)
    selected_pairs: set[tuple[str, pd.Timestamp]] = set()
    rows: list[dict] = []
    audit = {"anchors_without_ids": 0, "anchors_without_hard": 0, "anchors_without_bg": 0, "relaxation_counts": {}}

    def append_rows(chosen: pd.DataFrame, source: pd.Series, day_values: list[pd.Timestamp], role: str, level: int, scores: pd.Series) -> None:
        for position, (_, candidate) in enumerate(chosen.iterrows()):
            day = _normal_date(day_values[position])
            grid = str(candidate[GRID_COL])
            pair = (grid, day)
            if pair in known or pair in selected_pairs:
                continue
            row = candidate.to_dict()
            row.update(
                {
                    TIME_COL: day,
                    LABEL_COL: 0,
                    "样本类型": "负样本",
                    "负样本类别": "HCS-adapt-native-pool",
                    "sampling_role": role,
                    "sampling_score": float(scores.loc[candidate.name]),
                    "matching_relaxation_level": int(level),
                    "anchor_unique_id": str(source[GRID_COL]),
                    "anchor_time": _normal_date(source[TIME_COL]),
                    "source_positive_row_index": int(source.name),
                }
            )
            rows.append(row)
            selected_pairs.add(pair)
        key = f"{role}_level_{level}"
        audit["relaxation_counts"][key] = int(audit["relaxation_counts"].get(key, 0) + len(chosen))

    for source_index, source_value in positives.reset_index(drop=True).iterrows():


        selected_pairs.clear()
        source = source_value.copy()
        source.name = source_index
        anchor_date = _normal_date(source[TIME_COL])
        same_date_available = pool.loc[~pool[GRID_COL].map(lambda grid: (str(grid), anchor_date) in known or (str(grid), anchor_date) in selected_pairs)].copy()
        ids_pool, ids_level = _hcs_match(same_date_available, source, k_ids)
        ids_scores = 1.0 - ids_pool["hcs_B"]
        ids = _pick_rows(ids_pool, k_ids, ids_scores, rng)
        if ids.empty:
            audit["anchors_without_ids"] += 1
        append_rows(ids, source, [anchor_date] * len(ids), "HCS_IDS", ids_level, 1.0 - ids_pool["hcs_B"])

        dx = pd.to_numeric(same_date_available[X_COL], errors="coerce") - float(source[X_COL])
        dy = pd.to_numeric(same_date_available[Y_COL], errors="coerce") - float(source[Y_COL])
        distance = np.sqrt(dx * dx + dy * dy)
        hard_base = same_date_available.loc[distance.between(inner_m, outer_m, inclusive="both")].copy()
        hard_base = hard_base.loc[~hard_base[GRID_COL].map(lambda grid: (str(grid), anchor_date) in selected_pairs)]
        hard_pool, hard_level = _hcs_match(hard_base, source, k_hard)
        hard_scores = np.exp(-((hard_pool["hcs_B"] - cmed) ** 2) / (2.0 * sigma * sigma))
        hard = _pick_rows(hard_pool, k_hard, hard_scores, rng)
        if hard.empty:
            audit["anchors_without_hard"] += 1
        append_rows(hard, source, [anchor_date] * len(hard), "HCS_HARD", hard_level, hard_scores)

        bg_dates = _hcs_bg_dates(anchor_date, date_r3, seasonal_q, extreme_years, k_bg)
        bg_pool, bg_level = _hcs_match(pool, source, k_bg)
        bg_scores = 1.0 - bg_pool["hcs_B"]
        if not bg_dates or bg_pool.empty:
            audit["anchors_without_bg"] += 1
            continue
        bg = _pick_rows(bg_pool, min(k_bg, len(bg_dates)), bg_scores, rng)
        selected_days = [bg_dates[int(value)] for value in rng.choice(len(bg_dates), size=len(bg), replace=len(bg_dates) < len(bg))]
        append_rows(bg, source, selected_days, "HCS_BG", bg_level, bg_scores)

    return pd.DataFrame(rows), audit


def validate_negative_controls(
    frame: pd.DataFrame,
    known_positive_pairs: set[tuple[str, pd.Timestamp]],
    public_grid_ids: set[str],
    *,
    allow_duplicate_pairs: bool = False,
) -> dict[str, int]:
    """Reject label collisions, public-grid leakage, and duplicate grid-date controls."""
    _required_columns(frame, {GRID_COL, TIME_COL, LABEL_COL}, "negative controls")
    work = frame.copy()
    work[GRID_COL] = work[GRID_COL].astype(str)
    work[TIME_COL] = pd.to_datetime(work[TIME_COL], errors="raise").dt.normalize()
    known = _normal_pairs(known_positive_pairs)
    pairs = list(zip(work[GRID_COL], work[TIME_COL]))
    overlap = set(pairs) & known
    if overlap:
        raise ValueError(f"negative controls overlap known positive grid-date pairs: {len(overlap)}")
    public_overlap = set(work[GRID_COL]) & {str(value) for value in public_grid_ids}
    if public_overlap:
        raise ValueError(f"negative controls overlap public grid ids: {len(public_overlap)}")
    duplicate_count = int(work.duplicated([GRID_COL, TIME_COL]).sum())
    if duplicate_count and not allow_duplicate_pairs:
        raise ValueError(f"negative controls contain duplicate grid-date pairs: {duplicate_count}")
    return {
        "negative_count": int(len(work)),
        "known_positive_pair_overlap_count": 0,
        "public_grid_overlap_count": 0,
        "duplicate_grid_date_count": duplicate_count,
    }


def assemble_training_package(
    positives: pd.DataFrame,
    negatives: pd.DataFrame,
    *,
    method: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Assemble the fixed common-budget package without collapsing positive records."""
    _required_columns(positives, {GRID_COL, TIME_COL, LABEL_COL}, "positives")
    _required_columns(negatives, {GRID_COL, TIME_COL, LABEL_COL}, "negatives")
    positive = positives.copy().reset_index(drop=True)
    negative = negatives.copy().reset_index(drop=True)
    if not pd.to_numeric(positive[LABEL_COL], errors="raise").eq(1).all():
        raise ValueError("positive package contains non-positive labels")
    if not pd.to_numeric(negative[LABEL_COL], errors="raise").eq(0).all():
        raise ValueError("negative package contains non-negative labels")
    if len(negative) != 3 * len(positive):
        raise ValueError(
            f"common comparison requires a 1:3 train ratio: positive={len(positive)}, negative={len(negative)}"
        )
    positive["design_weight"] = 1.0
    positive["样本类型"] = "正样本"
    positive["负样本类别"] = ""
    positive["sampling_role"] = "POSITIVE"
    positive["dataset"] = "Train"
    negative["dataset"] = "Train"
    package = pd.concat([positive, negative], ignore_index=True, sort=False)
    audit: dict[str, object] = {
        "method": str(method),
        "total_count": int(len(package)),
        "positive_count": int(len(positive)),
        "negative_count": int(len(negative)),
        "negative_role_counts": negative.get("sampling_role", pd.Series(dtype=str)).value_counts().to_dict(),
        "train_ratio": "1:3",
    }
    return package, audit
