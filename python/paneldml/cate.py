# python/paneldml/cate.py
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import numpy.typing as npt

from paneldml import ElasticNetSpec, GbdtSpec, _HostLearnerAdapter, _extract_column, _paneldml_rs as _rs

__all__ = [
    "CATEPanel",
    "ModeratorBLPResult",
    "GATESResult",
]

WildWeightType = Literal["mammen", "rademacher"]
ResamplingType = Literal["unit_kfold", "block_time_kfold", "two_way_kfold"]


def _align_external_matrix(
    data: Any,
    cols: Sequence[str],
    source_indices: npt.NDArray[np.int64] | None,
    expected_n: int,
) -> npt.NDArray[np.float64]:
    """Extracts external moderator or proxy columns aligned to the upstream model's active rows."""
    mat = np.column_stack([_extract_column(data, c) for c in cols]).astype(np.float64, copy=False)
    if source_indices is not None and mat.shape[0] != expected_n:
        mat = mat[source_indices]
    if mat.shape[0] != expected_n:
        raise ValueError(f"Row mismatch: external frame has {mat.shape[0]} rows, model expects {expected_n}.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("External moderator/feature matrix contains NaN or Inf values.")
    return np.ascontiguousarray(mat, dtype=np.float64)


@dataclass
class ModeratorBLPResult:
    names: list[str]
    coef: npt.NDArray[np.float64]
    se: npt.NDArray[np.float64]
    t_stat: npt.NDArray[np.float64]
    p_value: npt.NDArray[np.float64]
    ci_lower_pw: npt.NDArray[np.float64]
    ci_upper_pw: npt.NDArray[np.float64]
    ci_lower_sim: npt.NDArray[np.float64]
    ci_upper_sim: npt.NDArray[np.float64]
    vcov: npt.NDArray[np.float64]
    sim_crit: float
    joint_het_p: float
    signal_label: str
    n_obs: int
    min_clusters: int

    def __str__(self) -> str:
        return (
            f"PanelDML CATE Moderator BLP ({self.signal_label}, n={self.n_obs}, "
            f"joint het p={self.joint_het_p:.4g})"
        )

    @property
    def pt_lower(self) -> npt.NDArray[np.float64]:
        return self.ci_lower_pw

    @property
    def pt_upper(self) -> npt.NDArray[np.float64]:
        return self.ci_upper_pw

    @property
    def sim_lower(self) -> npt.NDArray[np.float64]:
        return self.ci_lower_sim

    @property
    def sim_upper(self) -> npt.NDArray[np.float64]:
        return self.ci_upper_sim

    @property
    def joint_heterogeneity_p_value(self) -> float:
        return self.joint_het_p

    def to_dataframe(self, backend: Literal["pandas", "polars"] = "pandas") -> Any:
        payload = {
            "term": self.names,
            "coef": self.coef,
            "se": self.se,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "ci_pw_low": self.ci_lower_pw,
            "ci_pw_high": self.ci_upper_pw,
            "ci_sim_low": self.ci_lower_sim,
            "ci_sim_high": self.ci_upper_sim,
        }
        if backend == "polars":
            import polars as pl
            return pl.DataFrame(payload)
        import pandas as pd
        return pd.DataFrame(payload)

    def plot(self, ax: Any = None, title: str | None = None, save_path: str | None = None) -> Any:
        """Render Moderator BLP figure."""
        import matplotlib.pyplot as plt
        standalone = ax is None
        if standalone:
            fig = plt.figure(figsize=(8.6, 4.9), dpi=300, facecolor="#ffffff")
            hdr = fig.add_axes([0.07, 0.80, 0.88, 0.16])
            hdr.axis("off")
            hdr.text(0.0, 0.84, "PANELDML  ·  SECTION 04  ·  MODERATOR BLP",
                     fontsize=8.8, fontweight="bold", color="#9a7332", family="sans-serif")
            hdr.text(0.0, 0.42, title or "Heterogeneous Treatment Effect Moderator BLP",
                     fontsize=17, fontweight="bold", color="#0f172a", family="serif")
            hdr.plot([0.0, 1.0], [0.24, 0.24], color="#b08d57", lw=0.85, alpha=0.65, clip_on=False)
            hdr.text(0.0, 0.02, f"{self.signal_label} orthogonal signal · Joint heterogeneity p = {self.joint_het_p:.4f}",
                     fontsize=9.5, color="#475569", family="sans-serif")
            ax = fig.add_axes([0.16, 0.16, 0.78, 0.56], facecolor="#ffffff")
            fig.text(0.07, 0.03, "Source: paneldml CATEPanel · Pure-Rust faer engine", fontsize=7.6, color="#64748b")
            fig.text(0.95, 0.03, "95% Pointwise & Mammen sup-t Simultaneous Bands",
                     fontsize=7.6, color="#64748b", ha="right")
        else:
            ax.set_facecolor("#ffffff")
        y_pos = np.arange(len(self.names))
        ax.grid(axis="x", color="#e2e8f0", lw=0.7, zorder=0)
        ax.hlines(y_pos, self.ci_lower_sim, self.ci_upper_sim, color="#c5d7ea", lw=6.0,
                  label="95% Simultaneous (sup-t)", zorder=2)
        ax.hlines(y_pos, self.ci_lower_pw, self.ci_upper_pw, color="#1d4e89", lw=2.4,
                  label="95% Pointwise", zorder=3)
        ax.plot(self.coef, y_pos, "o", color="#1d4e89", markerfacecolor="#ffffff",
                markeredgewidth=1.6, markersize=6.5, label="BLP Estimate", zorder=4)
        ax.axvline(0.0, color="#b07d2b", ls="--", lw=1.1, zorder=1)
        ax.set_yticks(y_pos, [n.replace("_", " ").title() for n in self.names])
        ax.set_xlabel("Moderator CATE Coefficient", fontsize=9.5, color="#0f172a")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#94a3b8")
            ax.spines[sp].set_linewidth(0.85)
        ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#d6d3cb", framealpha=1.0,
                  loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, fontsize=8.5)
        if standalone and save_path:
            ax.figure.savefig(save_path, dpi=300, facecolor="#ffffff")
        return (ax.figure, ax) if standalone else ax


@dataclass
class GATESResult:
    group_gamma: npt.NDArray[np.float64]
    group_se: npt.NDArray[np.float64]
    group_mean_proxy: npt.NDArray[np.float64]
    group_n: npt.NDArray[np.int64]
    ci_lower_pw: npt.NDArray[np.float64]
    ci_upper_pw: npt.NDArray[np.float64]
    ci_lower_sim: npt.NDArray[np.float64]
    ci_upper_sim: npt.NDArray[np.float64]
    blp_ate: float
    blp_ate_se: float
    blp_het: float
    blp_het_se: float
    blp_het_p: float
    top_minus_bottom: float
    top_minus_bottom_se: float
    top_minus_bottom_p: float
    sim_crit: float
    joint_het_p: float
    proxy_scores: npt.NDArray[np.float64]
    group_assignments: npt.NDArray[np.uint32]
    _source_data: Any = None
    _source_indices: npt.NDArray[np.int64] | None = None

    @property
    def n_groups(self) -> int:
        return int(len(self.group_gamma))

    @property
    def gamma(self) -> npt.NDArray[np.float64]:
        return self.group_gamma

    @property
    def beta_ate(self) -> float:
        return self.blp_ate

    @property
    def beta_het(self) -> float:
        return self.blp_het

    @property
    def p_value_het(self) -> float:
        return self.blp_het_p

    @property
    def joint_heterogeneity_p_value(self) -> float:
        return self.joint_het_p

    @property
    def tb_diff(self) -> float:
        return self.top_minus_bottom

    @property
    def tb_p_value(self) -> float:
        return self.top_minus_bottom_p

    def to_dataframe(self, backend: Literal["pandas", "polars"] = "pandas") -> Any:
        g_idx = np.arange(1, len(self.group_gamma) + 1)
        payload = {
            "group": [f"G{g}" for g in g_idx],
            "n_obs": self.group_n,
            "mean_proxy": self.group_mean_proxy,
            "gamma": self.group_gamma,
            "se": self.group_se,
            "ci_pw_low": self.ci_lower_pw,
            "ci_pw_high": self.ci_upper_pw,
            "ci_sim_low": self.ci_lower_sim,
            "ci_sim_high": self.ci_upper_sim,
        }
        if backend == "polars":
            import polars as pl
            return pl.DataFrame(payload)
        import pandas as pd
        return pd.DataFrame(payload)

    def clan(
        self,
        variables: Sequence[str],
        data: Any | None = None,
        groups: tuple[int, int] | None = None,
    ) -> Any:
        """Classification Analysis (CLAN): compares feature means between most & least affected groups."""
        import pandas as pd
        frame = self._source_data if data is None else data
        mat = _align_external_matrix(frame, variables, self._source_indices, len(self.group_assignments))
        g_lo, g_hi = groups if groups is not None else (1, len(self.group_gamma))
        m_lo = self.group_assignments == g_lo
        m_hi = self.group_assignments == g_hi
        rows = []
        for j, name in enumerate(variables):
            v_lo, v_hi = mat[m_lo, j], mat[m_hi, j]
            diff = float(v_hi.mean() - v_lo.mean())
            se = math.sqrt(float(v_hi.var(ddof=1) / len(v_hi) + v_lo.var(ddof=1) / len(v_lo)))
            z = diff / se if se > 0 else float("nan")
            rows.append({
                "variable": name,
                f"mean_G{g_lo}": float(v_lo.mean()),
                f"mean_G{g_hi}": float(v_hi.mean()),
                "diff_top_minus_bottom": diff,
                "diff_hi_minus_lo": diff,
                "se": se,
                "z_stat": z,
            })
        return pd.DataFrame(rows)

    def plot(self, ax: Any = None, title: str | None = None, save_path: str | None = None) -> Any:
        """Render Sorted GATES profile."""
        import matplotlib.pyplot as plt
        standalone = ax is None
        if standalone:
            fig = plt.figure(figsize=(8.8, 5.1), dpi=300, facecolor="#ffffff")
            hdr = fig.add_axes([0.07, 0.80, 0.88, 0.16])
            hdr.axis("off")
            hdr.text(0.0, 0.84, "PANELDML  ·  SECTION 05  ·  SORTED GATES PROFILE",
                     fontsize=8.8, fontweight="bold", color="#9a7332", family="sans-serif")
            hdr.text(0.0, 0.42, title or "Sorted Group Average Treatment Effects (GATES)",
                     fontsize=17, fontweight="bold", color="#0f172a", family="serif")
            hdr.plot([0.0, 1.0], [0.24, 0.24], color="#b08d57", lw=0.85, alpha=0.65, clip_on=False)
            hdr.text(0.0, 0.02,
                     f"Top-minus-bottom Δ(G{len(self.group_gamma)} − G1) = {self.top_minus_bottom:+.3f} "
                     f"(p = {self.top_minus_bottom_p:.4f}) · Overall BLP ATE = {self.blp_ate:+.3f}",
                     fontsize=9.5, color="#475569", family="sans-serif")
            ax = fig.add_axes([0.11, 0.16, 0.83, 0.54], facecolor="#ffffff")
            fig.text(0.07, 0.03, "Source: paneldml CATEPanel · Cross-fitted proxy sorting", fontsize=7.6, color="#64748b")
            fig.text(0.95, 0.03, "Two-Way Clustered Wild Multiplier sup-t Bands",
                     fontsize=7.6, color="#64748b", ha="right")
        else:
            ax.set_facecolor("#ffffff")
        x = np.arange(1, len(self.group_gamma) + 1)
        ax.grid(axis="y", color="#e2e8f0", lw=0.7, zorder=0)
        ax.fill_between(x, self.ci_lower_sim, self.ci_upper_sim, color="#c5d7ea", alpha=0.55,
                        label="95% Simultaneous (sup-t)", zorder=1)
        ax.fill_between(x, self.ci_lower_pw, self.ci_upper_pw, color="#1d4e89", alpha=0.18,
                        label="95% Pointwise", zorder=2)
        ax.plot(x, self.group_gamma, "-o", color="#1d4e89", lw=2.1, ms=6.2,
                markerfacecolor="#ffffff", markeredgewidth=1.6, label="GATES Estimate", zorder=4)
        ax.axhline(self.blp_ate, color="#b07d2b", ls="--", lw=1.2,
                   label=f"Overall ATE ({self.blp_ate:.3f})", zorder=3)
        ax.set_xticks(x, [f"Quantile\nG{g}" for g in x])
        ax.set_ylabel("Subgroup Average Treatment Effect", fontsize=9.5, color="#0f172a")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#94a3b8")
            ax.spines[sp].set_linewidth(0.85)
        ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#d6d3cb", framealpha=1.0,
                  loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, fontsize=8.3)
        if standalone and save_path:
            ax.figure.savefig(save_path, dpi=300, facecolor="#ffffff")
        return (ax.figure, ax) if standalone else ax


class CATEPanel:
    """Attaches directly to any fitted PLPR, IRM, or LPDML model for Moderator BLP and GATES."""

    def __init__(self, model: Any, horizon: int | None = None) -> None:
        if not getattr(model, "_fitted", False):
            raise RuntimeError("Upstream paneldml model must be fitted before instantiating CATEPanel.")
        self.model = model
        self.horizon = horizon
        self._signal_kind, self._primary, self._secondary, self._signal_label = self._extract_signal()

    def _extract_signal(self) -> tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64] | None, str]:
        if self.horizon is not None and hasattr(self.model._raw_res, "horizon_state"):
            st = self.model._raw_res.horizon_state(int(self.horizon))
            self._horizon_state = st
            return (
                "robinson",
                np.asarray(st.y_tilde, dtype=np.float64),
                np.asarray(st.d_tilde, dtype=np.float64),
                f"Robinson R-Learner (h={self.horizon})",
            )
        if hasattr(self.model, "pseudo_outcomes_") and self.model.pseudo_outcomes_ is not None:
            return "doubly_robust", np.asarray(self.model.pseudo_outcomes_, dtype=np.float64), None, "Doubly Robust (AIPW)"
        if hasattr(self.model, "y_tilde_") and hasattr(self.model, "d_tilde_"):
            return (
                "robinson",
                np.asarray(self.model.y_tilde_, dtype=np.float64),
                np.asarray(self.model.d_tilde_, dtype=np.float64),
                "Robinson R-Learner",
            )
        raise TypeError("Model does not expose IRM pseudo_outcomes_ or PLPR/LPDML orthogonal residuals.")

    def blp(
        self,
        moderators: Sequence[str],
        data: Any | None = None,
        center_moderators: bool = True,
        n_boot: int = 2000,
        weights: WildWeightType = "mammen",
        alpha: float = 0.05,
        seed: int = 42,
    ) -> ModeratorBLPResult:
        frame = self.model._data if data is None else data
        mod_mat = _align_external_matrix(frame, moderators, getattr(self.model, "_source_indices", None), len(self._primary))
        raw = _rs.estimate_moderator_blp_py(
            self._signal_kind,
            self._primary,
            self._secondary,
            mod_mat,
            self.model._clusters,
            center_moderators,
            int(n_boot),
            weights,
            float(alpha),
            int(seed),
        )
        names = ["intercept", *list(moderators)]
        return ModeratorBLPResult(
            names=names,
            coef=np.asarray(raw.coef),
            se=np.asarray(raw.se),
            t_stat=np.asarray(raw.t_stat),
            p_value=np.asarray(raw.p_value),
            ci_lower_pw=np.asarray(raw.ci_lower_pw),
            ci_upper_pw=np.asarray(raw.ci_upper_pw),
            ci_lower_sim=np.asarray(raw.ci_lower_sim),
            ci_upper_sim=np.asarray(raw.ci_upper_sim),
            vcov=np.asarray(raw.vcov),
            sim_crit=float(raw.sim_crit),
            joint_het_p=float(raw.joint_het_p),
            signal_label=self._signal_label,
            n_obs=int(raw.n_obs),
            min_clusters=int(raw.min_clusters),
        )

    def gates(
        self,
        features: Sequence[str] | None = None,
        data: Any | None = None,
        learner: str | ElasticNetSpec | GbdtSpec | Any = "rust_lasso",
        n_groups: int = 5,
        n_folds: int = 5,
        resampling: ResamplingType = "unit_kfold",
        n_boot: int = 2000,
        weights: WildWeightType = "mammen",
        alpha: float = 0.05,
        seed: int = 42,
    ) -> GATESResult:
        frame = self.model._data if data is None else data
        feat_cols = self.model.x if features is None else features
        st = getattr(self, "_horizon_state", None)
        src_indices = np.asarray(st.source_indices, dtype=np.int64) if st is not None else getattr(self.model, "_source_indices", None)
        u_ids = np.asarray(st.unit_id, dtype=np.uint32) if st is not None else self.model._unit_id
        t_ids = np.asarray(st.time_id, dtype=np.uint32) if st is not None else self.model._time_id
        clusters = [np.asarray(c, dtype=np.uint32) for c in st.clusters] if st is not None else self.model._clusters

        x_mat = _align_external_matrix(frame, feat_cols, src_indices, len(self._primary))
        enet_dict = None
        if isinstance(learner, ElasticNetSpec):
            learner_kind, enet_dict, host_adapter = "rust_elasticnet", learner.__dict__, None
        elif isinstance(learner, GbdtSpec):
            learner_kind, enet_dict, host_adapter = "rust_gbdt", learner.__dict__, None
        elif isinstance(learner, str):
            learner_kind, host_adapter = learner, None
        else:
            learner_kind, host_adapter = "host", _HostLearnerAdapter(learner)

        raw = _rs.estimate_gates_py(
            self._signal_kind,
            self._primary,
            self._secondary,
            x_mat,
            u_ids,
            t_ids,
            clusters,
            int(n_groups),
            int(n_folds),
            int(n_folds),
            0,
            resampling,
            learner_kind,
            enet_dict,
            host_adapter,
            int(n_boot),
            weights,
            float(alpha),
            int(seed),
        )
        return GATESResult(
            group_gamma=np.asarray(raw.group_gamma),
            group_se=np.asarray(raw.group_se),
            group_mean_proxy=np.asarray(raw.group_mean_proxy),
            group_n=np.asarray(raw.group_n, dtype=np.int64),
            ci_lower_pw=np.asarray(raw.ci_lower_pw),
            ci_upper_pw=np.asarray(raw.ci_upper_pw),
            ci_lower_sim=np.asarray(raw.ci_lower_sim),
            ci_upper_sim=np.asarray(raw.ci_upper_sim),
            blp_ate=float(raw.blp_ate),
            blp_ate_se=float(raw.blp_ate_se),
            blp_het=float(raw.blp_het),
            blp_het_se=float(raw.blp_het_se),
            blp_het_p=float(raw.blp_het_p),
            top_minus_bottom=float(raw.top_minus_bottom),
            top_minus_bottom_se=float(raw.top_minus_bottom_se),
            top_minus_bottom_p=float(raw.top_minus_bottom_p),
            sim_crit=float(raw.sim_crit),
            joint_het_p=float(raw.joint_het_p),
            proxy_scores=np.asarray(raw.proxy_scores),
            group_assignments=np.asarray(raw.group_assignments, dtype=np.uint32) + 1,
            _source_data=frame,
            _source_indices=src_indices,
        )

    def _effective_gamma(self, gamma: npt.NDArray[np.float64] | None = None) -> tuple[npt.NDArray[np.float64], list[npt.NDArray[np.uint32]]]:
        st = getattr(self, "_horizon_state", None)
        clusters = [np.asarray(c, dtype=np.uint32) for c in st.clusters] if st is not None else [np.asarray(c, dtype=np.uint32) for c in self.model._clusters]
        if gamma is not None:
            return np.ascontiguousarray(gamma, dtype=np.float64), clusters
        if self._signal_kind == "doubly_robust":
            return np.ascontiguousarray(self._primary, dtype=np.float64), clusters
        yt = np.asarray(self._primary, dtype=np.float64)
        dt = np.asarray(self._secondary, dtype=np.float64)
        den = float(np.mean(dt * dt))
        theta_hat = float(np.mean(dt * yt) / max(den, 1e-12))
        eff_gamma = theta_hat + dt * (yt - theta_hat * dt) / max(den, 1e-12)
        return np.ascontiguousarray(eff_gamma, dtype=np.float64), clusters

    def policy_value(
        self,
        actions: Sequence[int] | npt.NDArray[Any] | bytes | bytearray,
        unit_cost: float = 0.0,
        gamma: npt.NDArray[np.float64] | None = None,
    ) -> Any:
        eff_gamma, clusters = self._effective_gamma(gamma)
        if isinstance(actions, (bytes, bytearray)):
            act_arr = np.ascontiguousarray(np.frombuffer(actions, dtype=np.uint8))
        else:
            act_arr = np.ascontiguousarray(np.asarray(actions, dtype=np.uint8))
        return _rs.evaluate_policy_value_py(eff_gamma, act_arr, float(unit_cost), clusters)

    def fit_policy_tree(
        self,
        moderators: Sequence[str],
        data: Any | None = None,
        depth: int = 2,
        unit_cost: float = 0.0,
        min_leaf_share: float = 0.10,
        n_thresholds: int = 12,
        gamma: npt.NDArray[np.float64] | None = None,
    ) -> Any:
        eff_gamma, clusters = self._effective_gamma(gamma)
        frame = self.model._data if data is None else data
        st = getattr(self, "_horizon_state", None)
        src_indices = np.asarray(st.source_indices, dtype=np.int64) if st is not None else getattr(self.model, "_source_indices", None)
        mod_mat = _align_external_matrix(frame, moderators, src_indices, len(eff_gamma))
        return _rs.fit_policy_tree_py(
            eff_gamma,
            mod_mat,
            list(moderators),
            clusters,
            int(depth),
            float(unit_cost),
            float(min_leaf_share),
            int(n_thresholds),
        )
