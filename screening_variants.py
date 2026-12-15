from __future__ import annotations
import hashlib
from typing import Iterable, Sequence
import copy
from pathlib import Path
from typing import Mapping
import numpy as np
import pandas as pd
from kg_structure_ablation_core import (apply_c1_neighbor_switch, apply_factor_class_constraint_switch,
    assign_background_risk_without_neighbor, fit_background_thresholds_without_neighbor, variant_plan)

def _refresh_attr_only_pool(raw_pool, model, structures, kg_support):
    """Recalculate R/C norms and evidence paths after pair evidence is removed."""


    model = copy.deepcopy(model)
    model["risk_closure_all"] = {
        uri: kg_support.compute_risk_path_closure_uri(
            uri, structures["grid_attrs"], model["attr_iv_map"], model["pair_iv_map"]
        )
        for uri in structures["grid_attrs"].keys()
    }
    enriched = kg_support.enrich_candidate_pool_kg(raw_pool, model, structures, fit_stats=True)
    return enriched, model

def _make_variant_background_builder(reference, spec: Mapping[str, object]):
    """Return a drop-in replacement for H10's background-candidate stage."""
    use_pair_evidence = bool(spec["use_pair_evidence"])
    use_neighbor_gate = bool(spec["use_neighbor_gate"])
    use_factor_class_constraints = bool(spec["use_factor_class_constraints"])
    variant_id = str(spec["variant_id"])

    def build_variant_background_candidates(args, positive, master_positive, public_ids, grid_projected, grid_lookup, output_dir):
        base = reference.base
        kg_support = reference.kg_support
        reference.print_header("[2/7] 基于 H10 C1 构建 KG 结构消融候选池")
        global_ids = set(master_positive[reference.UNIQUE_ID_COL].astype(str)) | set(positive[reference.UNIQUE_ID_COL].astype(str))
        empty = pd.DataFrame(columns=[reference.UNIQUE_ID_COL, reference.LON_COL, reference.LAT_COL, reference.TIME_COL])
        safe_pool, buffer_stats = kg_support.build_global_safe_pool_from_datasets(
            positive, master_positive, empty, grid_projected, global_ids
        )
        safe_pool[reference.UNIQUE_ID_COL] = safe_pool[reference.UNIQUE_ID_COL].map(reference.clean_id)
        before_public = len(safe_pool)
        safe_pool = safe_pool.loc[~safe_pool[reference.UNIQUE_ID_COL].isin(public_ids)].copy().reset_index(drop=True)
        if safe_pool.empty:
            raise ValueError("排除固定结构化公共评价网格后，Type2空间候选为空。")

        edge_df = kg_support.load_kg_edge_df()
        structures = kg_support.extract_graph_structures(edge_df)
        grid_mapping = reference.read_table(args.kg_grid_map, required=[reference.UNIQUE_ID_COL, "grid_uri"])
        kg_support.configure_grid_uri_lookup_from_mapping(
            grid_mapping, id_col=reference.UNIQUE_ID_COL, uri_col="grid_uri", graph_grid_uris=structures["grid_attrs"].keys()
        )
        attr_stats = reference.read_table(args.kg_attr_stats)
        full_model, raw_pool, full_enriched_pool, _ = kg_support.build_train_type2_models(
            train_pos_df=positive, safe_pool_df=safe_pool, grid_lookup_df=grid_lookup,
            structures=structures, attr_stats_df=attr_stats,
        )

        if use_pair_evidence:
            selection_model = copy.deepcopy(full_model)
            enriched_pool = full_enriched_pool.copy()
        else:
            selection_model = copy.deepcopy(full_model)
            selection_model["pair_iv_map"] = {}
            enriched_pool, selection_model = _refresh_attr_only_pool(
                raw_pool, selection_model, structures, kg_support
            )
        if enriched_pool.empty:
            raise ValueError("KG增强后的全部异网格候选为空。")

        scored = enriched_pool.copy().reset_index(drop=True)
        scored[reference.UNIQUE_ID_COL] = scored[reference.UNIQUE_ID_COL].map(reference.clean_id)
        lookup_cols = [
            column for column in (reference.UNIQUE_ID_COL, reference.LON_COL, reference.LAT_COL, "x_m", "y_m")
            if column in grid_lookup.columns
        ]
        scored = base.merge_grid_lookup_columns(scored, grid_lookup, lookup_cols)

        attribute_group_map = reference.build_attribute_group_map_from_stats(attr_stats)
        group_evidence = reference.compute_mechanism_evidence(
            candidate_ids=scored[reference.UNIQUE_ID_COL],
            grid_id_to_uri=kg_support.grid_id_to_uri,
            grid_attrs=structures["grid_attrs"],
            attr_iv_map=selection_model["attr_iv_map"],
            pair_iv_map=selection_model["pair_iv_map"],
            attribute_group_map=attribute_group_map,
        )
        group_evidence = group_evidence.merge(
            scored[[reference.UNIQUE_ID_COL, "neighbor_exposure_norm"]], on=reference.UNIQUE_ID_COL,
            how="left", validate="one_to_one",
        )
        mechanism_model = reference.fit_mechanism_model(
            group_evidence,
            risk_low_q=float(args.background_low_q),
            counter_high_q=float(args.background_high_q),
            neighbor_max_q=float(args.background_high_q),
        )
        group_evidence = reference.apply_noncompensatory_gate(
            group_evidence, mechanism_model, min_broken_groups=int(args.a_min_broken_groups)
        )
        group_evidence = apply_c1_neighbor_switch(
            group_evidence, use_neighbor_gate=use_neighbor_gate, min_broken_groups=int(args.a_min_broken_groups)
        )
        extra_cols = [col for col in group_evidence.columns if col != reference.UNIQUE_ID_COL and col not in scored.columns]
        scored = scored.merge(
            group_evidence[[reference.UNIQUE_ID_COL] + extra_cols], on=reference.UNIQUE_ID_COL,
            how="left", validate="one_to_one",
        )
        scored = reference.add_dominant_mechanisms(scored, reference.MECHANISM_GROUPS)
        scored = reference.add_spatial_blocks(scored, block_size_m=float(args.spatial_block_m))

        if use_neighbor_gate:
            thresholds = reference.fit_background_risk_thresholds(
                scored, low_q=float(args.background_low_q), high_q=float(args.background_high_q)
            )
            scored = reference.assign_background_risk_levels(scored, thresholds)
        else:
            thresholds = fit_background_thresholds_without_neighbor(
                scored, low_q=float(args.background_low_q), high_q=float(args.background_high_q)
            )
            scored = assign_background_risk_without_neighbor(scored, thresholds)
        active_risk_thresholds = reference.fit_c1_active_risk_thresholds(scored, active_q=float(args.b_active_risk_q))
        scored = reference.annotate_c1_mechanism_roles(
            scored, active_risk_thresholds=active_risk_thresholds, min_broken_groups=int(args.a_min_broken_groups)
        )
        scored = apply_factor_class_constraint_switch(
            scored, use_factor_class_constraints=use_factor_class_constraints
        )



        scored["kg_structure_variant"] = variant_id
        scored["pair_structure_used_for_selection"] = bool(use_pair_evidence)
        scored["neighbor_structure_used_for_selection"] = bool(use_neighbor_gate)
        scored["factor_class_constraint_used_for_selection"] = bool(use_factor_class_constraints)
        if not use_neighbor_gate:
            scored.loc[scored["c1_a_role_eligible"], "c1_role_rule"] = "L_background+core_break+amplifying_break+broken_count_ge_min（邻域不参与）"
            scored.loc[scored["c1_a_role_eligible"], "counterfactual_explanation"] = (
                "触发对照候选：低背景；核心机制与放大机制均断裂；邻域结构不参与本消融变体。"
            )

        scored.to_csv(output_dir / "Type2_C1_KG结构消融完整候选池_Train.csv", index=False, encoding="utf-8-sig")
        threshold_row = {**thresholds.to_dict(), "neighbor_structure_used": bool(use_neighbor_gate), "pair_structure_used": bool(use_pair_evidence)}
        pd.DataFrame([threshold_row]).to_csv(output_dir / "Type2_KG背景风险分层冻结阈值.csv", index=False, encoding="utf-8-sig")
        mechanism_threshold_row = {
            "variant": variant_id,
            "a_min_broken_groups": int(args.a_min_broken_groups),
            "a_break_risk_low_q": float(args.background_low_q),
            "a_break_counter_high_q": float(args.background_high_q),
            "a_neighbor_gate_used": bool(use_neighbor_gate),
            "factor_class_constraint_used": bool(use_factor_class_constraints),
            "b_active_risk_q": float(args.b_active_risk_q),
            **{f"{g}_a_break_risk_threshold": float(mechanism_model["groups"][g]["risk_threshold"]) for g in reference.MECHANISM_GROUPS},
            **{f"{g}_a_break_counter_threshold": float(mechanism_model["groups"][g]["counter_threshold"]) for g in reference.MECHANISM_GROUPS},
            **{f"{g}_b_active_risk_threshold": float(v) for g, v in active_risk_thresholds.items()},
        }
        pd.DataFrame([mechanism_threshold_row]).to_csv(output_dir / "Type2_C1_KG机制角色冻结阈值.csv", index=False, encoding="utf-8-sig")
        risk_summary = scored.groupby("background_risk_level", dropna=False).agg(
            grid_count=(reference.UNIQUE_ID_COL, "nunique"),
            risk_mean=("risk_closure_norm", "mean"),
            counter_mean=("counter_evidence_norm", "mean"),
            neighbor_mean=("neighbor_exposure_norm", "mean"),
            a_role_eligible_count=("c1_a_role_eligible", "sum"),
            b_role_eligible_count=("c1_b_role_eligible", "sum"),
        ).reset_index()
        risk_summary.to_csv(output_dir / "Type2_KG背景风险分层统计.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([{**buffer_stats, "before_public_exclusion": before_public, "after_public_exclusion": len(safe_pool)}]).to_csv(
            output_dir / "Type2_空间候选排除审计.csv", index=False, encoding="utf-8-sig"
        )
        scored.groupby(["background_risk_level", "c1_role_eligibility"], dropna=False).size().rename("candidate_count").reset_index().to_csv(
            output_dir / "Type2_C1_KG机制角色资格容量审计.csv", index=False, encoding="utf-8-sig"
        )
        return scored, selection_model, pd.DataFrame([threshold_row]), pd.DataFrame([mechanism_threshold_row]), pd.DataFrame([{**buffer_stats, "before_public_exclusion": before_public, "after_public_exclusion": len(safe_pool)}])

    return build_variant_background_candidates

def variant_spec(name):
    return next(x for x in variant_plan() if x["variant_id"] == name)


KG_ONLY_COLUMNS = {
    "risk_closure_norm", "counter_evidence_norm", "neighbor_exposure_norm",
    "neighbor_gate_pass", "background_risk_level", "mechanism_gate_pass",
}

def _require_columns(frame: pd.DataFrame, columns: Iterable[str], source: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError(f"{source}缺少字段：{missing}")

def _woe_lookup(positive: pd.Series, background: pd.Series) -> dict[str, float]:
    positive_counts = positive.astype(str).value_counts(dropna=False)
    background_counts = background.astype(str).value_counts(dropna=False)
    categories = sorted(set(positive_counts.index).union(background_counts.index))
    alpha = 0.5
    denominator_positive = float(positive_counts.sum()) + alpha * len(categories)
    denominator_background = float(background_counts.sum()) + alpha * len(categories)
    return {
        category: float(
            np.log(
                ((float(positive_counts.get(category, 0)) + alpha) / denominator_positive)
                / ((float(background_counts.get(category, 0)) + alpha) / denominator_background)
            )
        )
        for category in categories
    }

def _numeric_tokens(positive: pd.Series, candidates: pd.Series) -> tuple[pd.Series, pd.Series]:
    all_values = pd.concat([positive, candidates], ignore_index=True).astype(float)
    finite = all_values[np.isfinite(all_values)]
    if finite.empty:
        return pd.Series(["__MISSING__"] * len(positive), index=positive.index), pd.Series(["__MISSING__"] * len(candidates), index=candidates.index)
    edges = np.unique(np.quantile(finite, [0.0, 0.25, 0.50, 0.75, 1.0]))
    if len(edges) < 2:
        token = pd.Series(["BIN_0"] * len(positive), index=positive.index)
        return token, pd.Series(["BIN_0"] * len(candidates), index=candidates.index)
    edges[0] = -np.inf
    edges[-1] = np.inf
    labels = [f"BIN_{index}" for index in range(len(edges) - 1)]
    pos_token = pd.cut(positive.astype(float), bins=edges, labels=labels, include_lowest=True).astype(object).fillna("__MISSING__").astype(str)
    candidate_token = pd.cut(candidates.astype(float), bins=edges, labels=labels, include_lowest=True).astype(object).fillna("__MISSING__").astype(str)
    return pos_token, candidate_token

def build_tabular_background_levels(
    train_positive: pd.DataFrame,
    spatial_candidates: pd.DataFrame,
    *,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    low_quantile: float = 0.4,
    high_quantile: float = 0.6,
) -> tuple[pd.DataFrame, dict]:
    """Score candidates with independent table WOE, then assign L/M/H risk layers.

    This intentionally receives only Train positives and the spatially eligible
    Train candidate universe.  It never reads or accepts KG-derived fields.
    """
    features = list(numeric_features) + list(categorical_features)
    if not 0.0 < float(low_quantile) < float(high_quantile) < 1.0:
        raise ValueError("背景分层分位数必须满足0<low<high<1")
    _require_columns(train_positive, features, "Train正样本")
    _require_columns(spatial_candidates, ["unique_id", *features], "空间候选池")
    if not len(train_positive) or not len(spatial_candidates):
        raise ValueError("Train正样本与空间候选池均不能为空")
    active_kg_columns = sorted(KG_ONLY_COLUMNS.intersection(features))
    if active_kg_columns:
        raise ValueError(f"G3-Tab禁止将KG字段作为表格特征：{active_kg_columns}")

    score = pd.Series(0.0, index=spatial_candidates.index, dtype=float)
    feature_audit: dict[str, dict[str, int]] = {}
    for feature in numeric_features:
        pos_token, candidate_token = _numeric_tokens(train_positive[feature], spatial_candidates[feature])
        lookup = _woe_lookup(pos_token, candidate_token)
        score = score.add(candidate_token.map(lookup).astype(float), fill_value=0.0)
        feature_audit[feature] = {"kind": "numeric_binned_woe", "category_count": len(lookup)}
    for feature in categorical_features:
        pos_token = train_positive[feature].fillna("__MISSING__").astype(str)
        candidate_token = spatial_candidates[feature].fillna("__MISSING__").astype(str)
        lookup = _woe_lookup(pos_token, candidate_token)
        score = score.add(candidate_token.map(lookup).astype(float), fill_value=0.0)
        feature_audit[feature] = {"kind": "categorical_woe", "category_count": len(lookup)}

    low_threshold = float(score.quantile(float(low_quantile)))
    high_threshold = float(score.quantile(float(high_quantile)))
    out = spatial_candidates.copy()
    out["tabular_woe_score"] = score.astype(float)
    # Candidate scores can tie after categorical/binned WOE.  Rank within the
    # Train candidate pool by (score, unique_id), so the declared 40/20/40
    # strata remain non-empty and reproducible instead of collapsing to L/H.
    # Round machine-level accumulation noise before applying the documented
    # unique-id tie break; logically equal WOE scores must not be ordered by
    # floating-point residue.
    order = out.assign(_score=score.round(12)).sort_values(["_score", "unique_id"], kind="mergesort").index
    centered_rank = pd.Series((np.arange(len(out), dtype=float) + 0.5) / float(len(out)), index=order)
    rank_by_row = centered_rank.reindex(out.index)
    out["tabular_background_level"] = np.select(
        [rank_by_row.le(float(low_quantile)), rank_by_row.ge(float(high_quantile))], ["L", "H"], default="M"
    )
    audit = {
        "method": "train_only_tabular_woe",
        "fit_scope": "train_positive_vs_spatial_candidates",
        "kg_columns_used": [],
        "numeric_features": list(numeric_features),
        "categorical_features": list(categorical_features),
        "feature_audit": feature_audit,
        "low_quantile": float(low_quantile),
        "high_quantile": float(high_quantile),
        "low_threshold": low_threshold,
        "high_threshold": high_threshold,
        "level_assignment": "score_order_rank_quantile_round12_tie_break_unique_id",
        "level_counts": out["tabular_background_level"].value_counts().sort_index().to_dict(),
    }
    return out, audit

def susceptibility_builder(reference):
    def build(args, positive, master_positive, public_ids, grid_projected, grid_lookup, output_dir):
        kg = reference.kg_support
        global_ids = set(master_positive[reference.UNIQUE_ID_COL].astype(str)) | set(positive[reference.UNIQUE_ID_COL].astype(str))
        empty = pd.DataFrame(columns=[reference.UNIQUE_ID_COL, reference.LON_COL, reference.LAT_COL, reference.TIME_COL])
        pool, audit = kg.build_global_safe_pool_from_datasets(positive, master_positive, empty, grid_projected, global_ids)
        pool[reference.UNIQUE_ID_COL] = pool[reference.UNIQUE_ID_COL].map(reference.clean_id)
        pool = pool.loc[~pool[reference.UNIQUE_ID_COL].isin(public_ids)].copy().reset_index(drop=True)
        static = reference.read_static_low_memory(args.static_xlsx)
        pool = pool.merge(static, on=reference.UNIQUE_ID_COL, how="inner", validate="one_to_one")
        scored, woe_audit = build_tabular_background_levels(
            positive, pool, numeric_features=reference.STATIC_NUM_COLS,
            categorical_features=reference.STATIC_CAT_COLS,
            low_quantile=args.background_low_q, high_quantile=args.background_high_q,
        )
        cols = [c for c in (reference.UNIQUE_ID_COL, reference.LON_COL, reference.LAT_COL, "x_m", "y_m") if c in grid_lookup]
        scored = reference.base.merge_grid_lookup_columns(scored, grid_lookup, cols)
        scored["background_risk_level"] = scored["tabular_background_level"]
        scored["c1_a_role_eligible"] = scored.background_risk_level.eq("L")
        scored["c1_b_role_eligible"] = scored.background_risk_level.isin(["M", "H"])
        scored["c1_key_counter_group"] = "tabular_woe"
        scored["c1_key_risk_group"] = "tabular_woe"
        scored["counterfactual_explanation"] = np.where(
            scored.c1_a_role_eligible, "Low susceptibility with stronger rainfall.",
            "Moderate or high susceptibility with weaker rainfall.")
        scored = reference.add_spatial_blocks(scored, block_size_m=float(args.spatial_block_m))
        scored[[reference.UNIQUE_ID_COL, "tabular_woe_score", "tabular_background_level"]].to_csv(
            output_dir / "susceptibility_candidates.csv", index=False, encoding="utf-8-sig")
        thresholds = pd.DataFrame([woe_audit])
        thresholds.to_csv(output_dir / "susceptibility_thresholds.csv", index=False, encoding="utf-8-sig")
        return scored, {}, thresholds, pd.DataFrame([{"method": "SUSCEPTIBILITY"}]), pd.DataFrame([audit])
    return build


def build_susceptibility_queues(reference, candidates, positive_count, seed, output_dir):
    quotas = reference.split_c1_dual_arm_quotas(int(positive_count))
    levels = dict(zip(reference.C1_ACTIVE_STRATA, ("L", "M", "H")))
    queues, initial_parts, backup_parts = {}, [], []
    for stratum in reference.C1_ACTIVE_STRATA:
        pool = candidates.loc[candidates["background_risk_level"].eq(levels[stratum])].copy()
        pool["_key"] = pool[reference.UNIQUE_ID_COL].astype(str).map(
            lambda value: hashlib.sha256(f"{seed}|{stratum}|{value}".encode("utf-8")).hexdigest())
        pool = pool.sort_values(["_key", reference.UNIQUE_ID_COL], kind="mergesort").drop(columns="_key")
        quota = int(quotas[stratum])
        if len(pool) < quota:
            raise ValueError(f"Insufficient candidates for {stratum}")
        pool = pool.head(quota + max(80, int(np.ceil(quota * 0.5))))
        queue = reference._annotate_stratum(pool, stratum)
        queue["grid_selection_stage"] = np.where(np.arange(len(queue)) < quota, "initial", "backup")
        queue["grid_priority"] = np.arange(1, len(queue) + 1)
        queues[stratum] = queue
        initial_parts.append(queue.iloc[:quota].copy())
        backup_parts.append(queue.iloc[quota:].copy())
    initial = pd.concat(initial_parts, ignore_index=True)
    backup = pd.concat(backup_parts, ignore_index=True)
    if pd.concat([initial, backup])[reference.UNIQUE_ID_COL].duplicated().any():
        raise ValueError("Duplicate susceptibility candidates")
    initial.to_csv(output_dir / "Type2_C1双臂_初始固定网格名单.csv", index=False, encoding="utf-8-sig")
    backup.to_csv(output_dir / "Type2_C1双臂_同层候补网格名单.csv", index=False, encoding="utf-8-sig")
    return queues, initial, backup


def install_variant(reference, name):
    if name == "KG_FULL":
        return
    original_annotate = reference._annotate_stratum
    if name == "SUSCEPTIBILITY":
        reference.build_kg_background_candidates = susceptibility_builder(reference)
        spec = None
    else:
        spec = variant_spec(name)
        reference.build_kg_background_candidates = _make_variant_background_builder(reference, spec)

    def annotate(frame, stratum):
        out = original_annotate(frame, stratum)
        out["kg_structure_variant"] = name
        if name == "SUSCEPTIBILITY":
            out["grid_selection_strategy"] = "random_within_susceptibility_stratum"
            out["grid_selection_mechanism_role"] = "susceptibility_stratum"
            out["grid_selection_mechanism"] = "single_factor_association"
            out["kg_mechanism_role_used_for_selection"] = False
            out["type2_scene"] = np.where(out.type2_arm.eq("A_TRIGGER_COUNTERFACTUAL"),
                "SUSCEPTIBILITY_LOW_WITH_STRONGER_RAIN", "SUSCEPTIBILITY_MID_HIGH_WITH_WEAK_RAIN")
        else:
            out["pair_structure_used_for_selection"] = spec["use_pair_evidence"]
            out["neighbor_structure_used_for_selection"] = spec["use_neighbor_gate"]
            out["factor_class_constraint_used_for_selection"] = spec["use_factor_class_constraints"]
            if not spec["use_neighbor_gate"] and stratum == reference.C1_ARM_A:
                out["grid_selection_mechanism_role"] = "core_and_amplifying_break_without_neighbor"
        return out
    reference._annotate_stratum = annotate
