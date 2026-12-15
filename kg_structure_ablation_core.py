"""KG结构消融的最小改动规则（仅供02构建脚本调用）。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BackgroundThresholdsWithoutNeighbor:
    risk_low: float
    risk_high: float
    counter_low_min: float
    counter_high_max: float
    low_q: float
    high_q: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def variant_plan() -> list[dict[str, object]]:
    return [
        {"variant_id": "KG_FULL", "label": "完整 KG（H10 C1 冻结参照）", "use_pair_evidence": True, "use_neighbor_gate": True, "use_factor_class_constraints": True, "rebuild_type2": False},
        {"variant_id": "KG_NO_NEIGHBOR", "label": "去邻域 KG（保留属性与属性组合证据）", "use_pair_evidence": True, "use_neighbor_gate": False, "use_factor_class_constraints": True, "rebuild_type2": True},
        {"variant_id": "KG_NO_PAIR", "label": "去属性组合 KG（保留属性与邻域证据）", "use_pair_evidence": False, "use_neighbor_gate": True, "use_factor_class_constraints": True, "rebuild_type2": True},
        {"variant_id": "KG_ATTR_ONLY", "label": "仅属性证据 KG（不使用组合与邻域结构）", "use_pair_evidence": False, "use_neighbor_gate": False, "use_factor_class_constraints": True, "rebuild_type2": True},
        {"variant_id": "KG_NO_FACTOR_CLASS", "label": "去环境因子类约束 KG（保留完整易发性分层）", "use_pair_evidence": True, "use_neighbor_gate": True, "use_factor_class_constraints": False, "rebuild_type2": True},
    ]


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        raise KeyError(f"候选表缺少字段：{column}")
    value = pd.to_numeric(frame[column], errors="coerce")
    if value.isna().any():
        raise ValueError(f"字段{column}存在无法解析或缺失值：{int(value.isna().sum())}")
    return value.astype(float)


def fit_background_thresholds_without_neighbor(candidates: pd.DataFrame, low_q: float = 0.40, high_q: float = 0.60) -> BackgroundThresholdsWithoutNeighbor:
    if candidates.empty:
        raise ValueError("候选表为空，无法学习背景风险阈值。")
    if not 0.0 < float(low_q) < float(high_q) < 1.0:
        raise ValueError("必须满足0<low_q<high_q<1。")
    risk = _numeric(candidates, "risk_closure_norm")
    counter = _numeric(candidates, "counter_evidence_norm")
    return BackgroundThresholdsWithoutNeighbor(
        risk_low=float(risk.quantile(low_q)), risk_high=float(risk.quantile(high_q)),
        counter_low_min=float(counter.quantile(low_q)), counter_high_max=float(counter.quantile(high_q)),
        low_q=float(low_q), high_q=float(high_q),
    )


def assign_background_risk_without_neighbor(candidates: pd.DataFrame, thresholds: BackgroundThresholdsWithoutNeighbor) -> pd.DataFrame:
    """保持原C1非补偿R/C逻辑，唯一删除邻域NE项。"""
    out = candidates.copy()
    risk = _numeric(out, "risk_closure_norm")
    counter = _numeric(out, "counter_evidence_norm")
    low = risk.le(thresholds.risk_low) & counter.ge(thresholds.counter_low_min)
    high = (~low) & risk.ge(thresholds.risk_high) & counter.le(thresholds.counter_high_max)
    out["background_risk_level"] = np.select([low, high], ["L", "H"], default="M")
    out["background_low_rule_pass"] = low.astype(bool)
    out["background_high_rule_pass"] = high.astype(bool)
    out["background_risk_rule"] = np.where(low, "R<=Qlow AND C>=Qlow（邻域不参与）", np.where(high, "R>=Qhigh AND C<=Qhigh（邻域不参与）", "otherwise_medium"))
    out["neighbor_structure_used_for_background"] = False
    return out


def apply_c1_neighbor_switch(candidates: pd.DataFrame, *, use_neighbor_gate: bool, min_broken_groups: int) -> pd.DataFrame:
    """仅开关原C1 A臂的邻域门控，不改变五类机制断裂状态。"""
    required = {"broken_group_count", "core_break_pass", "amplifying_break_pass"}
    missing = sorted(required - set(candidates.columns))
    if missing:
        raise KeyError(f"C1门控输入缺少字段：{missing}")
    out = candidates.copy()
    if use_neighbor_gate:
        if "neighbor_gate_pass" not in out.columns:
            raise KeyError("完整KG门控缺少neighbor_gate_pass")
        out["neighbor_gate_pass"] = out["neighbor_gate_pass"].fillna(False).astype(bool)
        out["neighbor_gate_rule"] = "neighbor_exposure<=Train_Qhigh"
    else:
        out["neighbor_gate_pass"] = True
        out["neighbor_gate_rule"] = "not_used"
    out["mechanism_gate_pass"] = (
        pd.to_numeric(out["broken_group_count"], errors="coerce").fillna(0).ge(int(min_broken_groups))
        & out["core_break_pass"].fillna(False).astype(bool)
        & out["amplifying_break_pass"].fillna(False).astype(bool)
        & out["neighbor_gate_pass"].astype(bool)
    )
    out["neighbor_structure_used_for_a_role"] = bool(use_neighbor_gate)
    return out


def apply_factor_class_constraint_switch(candidates: pd.DataFrame, *, use_factor_class_constraints: bool) -> pd.DataFrame:
    """Optionally remove only the core/auxiliary factor-class role constraints.

    The complete background-risk tier and the A-arm neighbor condition are
    retained.  This makes the switch a nested ablation of environmental-factor
    class eligibility, rather than a different susceptibility or rainfall rule.
    """
    required = {
        "background_risk_level",
        "neighbor_gate_pass",
        "c1_a_role_eligible",
        "c1_b_role_eligible",
        "c1_role_eligibility",
        "c1_role_rule",
        "counterfactual_explanation",
    }
    missing = sorted(required - set(candidates.columns))
    if missing:
        raise KeyError(f"环境因子类约束消融输入缺少字段：{missing}")
    out = candidates.copy()
    out["factor_class_constraint_used"] = bool(use_factor_class_constraints)
    if use_factor_class_constraints:
        return out

    level = out["background_risk_level"].astype(str)
    neighbor_pass = out["neighbor_gate_pass"].fillna(False).astype(bool)
    a_eligible = level.eq("L") & neighbor_pass
    b_eligible = level.isin(("M", "H"))
    if (a_eligible & b_eligible).any():
        raise RuntimeError("去环境因子类约束后同一候选同时满足A/B资格。")

    out["c1_a_role_eligible"] = a_eligible
    out["c1_b_role_eligible"] = b_eligible
    out["c1_role_eligibility"] = "INELIGIBLE"
    out.loc[a_eligible, "c1_role_eligibility"] = "A_TRIGGER_COUNTERFACTUAL_ELIGIBLE"
    out.loc[b_eligible, "c1_role_eligibility"] = "B_BACKGROUND_COUNTERFACTUAL_ELIGIBLE"
    out["c1_role_rule"] = "not_eligible"
    out.loc[a_eligible, "c1_role_rule"] = "L_background+neighbor_gate（不施加环境因子类约束）"
    out.loc[b_eligible, "c1_role_rule"] = "M_or_H_background（不施加环境因子类约束）"
    out.loc[a_eligible, "counterfactual_explanation"] = "触发对照候选：低易发性且邻域条件通过；不施加环境因子类约束。"
    out.loc[b_eligible, "counterfactual_explanation"] = "背景对照候选：中高易发性；不施加环境因子类约束。"
    return out
