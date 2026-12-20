# python/paneldml/__init__.py
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import numpy.typing as npt

from paneldml import _paneldml_rs as _rs

__version__ = "0.1.0"
__doi__ = "10.5281/zenodo.25454749"
__citation__ = (
    "Sarkodie, S. A. (2026). paneldml: Panel-Native Double/Debiased Machine Learning "
    "with High-Dimensional Fixed Effects and Multi-Way Inference (Version v0.1.0) "
    "[Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25454749"
)

__all__ = [
    "ElasticNetSpec",
    "GbdtSpec",
    "PLPRSummary",
    "PLPR",
    "LPDML",
    "PLPIV",
    "IRM",
    "IRM_Panel",
    "StaggeredDiD",
    "CSDML",
    "ABDML",
    "PPML_DML",
    "IPCW_Panel",
]

FeStrategyType = Literal["within", "cre", "cre_twoway", "ife", "none"]
ResamplingType = Literal["unit_kfold", "block_time_kfold", "two_way_kfold"]
VceType = Literal["cluster", "driscoll_kraay", "newey_west"]


@dataclass(frozen=True)
class ElasticNetSpec:
    """Configuration for Tier 1 native Rust coordinate-descent ElasticNet/Lasso."""

    alpha: float = 1.0
    n_lambda: int = 100
    cv_folds: int = 5
    rule: Literal["min", "1se"] = "min"
    tol: float = 1e-7


@dataclass(frozen=True)
class GbdtSpec:
    """Configuration for Tier 1 native Rust Histogram Gradient Boosted Trees."""

    n_estimators: int = 80
    max_depth: int = 3
    learning_rate: float = 0.08
    min_samples_leaf: int = 8
    l2_reg: float = 1.0
    n_bins: int = 64
    subsample: float = 0.85


@dataclass
class PLPRSummary:
    """Structured estimation summary returned by `model.summary()`."""

    estimator: str
    theta: float
    se: float
    t_stat: float
    p_value: float
    ci_lower: float
    ci_upper: float
    n_obs: int
    min_clusters: int
    r2_y: float
    r2_d: float
    rmse_y: float
    rmse_d: float
    fe_strategy: str
    resampling: str
    n_reps: int
    boot_ci_lower: float | None = None
    boot_ci_upper: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        lines = [
            f"PanelDML: {self.estimator} Summary",
            f"  theta = {self.theta:.6f}  (SE = {self.se:.6f}, t = {self.t_stat:.3f}, p = {self.p_value:.4g})",
            f"  95% CI = [{self.ci_lower:.6f}, {self.ci_upper:.6f}]",
            f"  n_obs = {self.n_obs}, min_clusters = {self.min_clusters}, fe = {self.fe_strategy}, resampling = {self.resampling}",
            f"  Nuisance R2: Y={self.r2_y:.4f}, D={self.r2_d:.4f}",
        ]
        if self.boot_ci_lower is not None and self.boot_ci_upper is not None:
            lines.append(
                f"  Wild Bootstrap 95% CI = [{self.boot_ci_lower:.6f}, {self.boot_ci_upper:.6f}]"
            )
        return "\n".join(lines)


class _HostLearnerAdapter:
    """Wraps a single sklearn/LightGBM/XGBoost estimator or a list (SuperLearner)."""

    def __init__(self, learner: Any, cv_folds: int = 5, seed: int = 42) -> None:
        self._learners = list(learner) if isinstance(learner, (list, tuple)) else [learner]
        for est in self._learners:
            if not (hasattr(est, "fit") and hasattr(est, "predict")):
                raise TypeError(f"Learner {est!r} must implement .fit(X, y) and .predict(X).")
        self._cv_folds = cv_folds
        self._seed = seed

    def fit(self, x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> "_HostLearnerAdapter":
        if len(self._learners) == 1:
            self._single = self._clone_or_self(self._learners[0])
            self._single.fit(x, y)
            self._weights = np.array([1.0], dtype=np.float64)
            return self

        n, m = x.shape[0], len(self._learners)
        rng = np.random.default_rng(self._seed)
        perm = rng.permutation(n)
        fold_ids = np.empty(n, dtype=np.int32)
        fold_ids[perm] = np.arange(n) % self._cv_folds

        meta_z = np.zeros((n, m), dtype=np.float64)
        for v in range(self._cv_folds):
            tr_mask = fold_ids != v
            va_mask = ~tr_mask
            for j, est in enumerate(self._learners):
                cloned = self._clone_or_self(est)
                cloned.fit(x[tr_mask], y[tr_mask])
                meta_z[va_mask, j] = np.asarray(cloned.predict(x[va_mask]), dtype=np.float64)

        self._weights = np.asarray(_rs.solve_superlearner_weights_py(meta_z, y, True), dtype=np.float64)
        self._fitted_models = []
        for j, w in enumerate(self._weights):
            if w > 0.0:
                cloned = self._clone_or_self(self._learners[j])
                cloned.fit(x, y)
                self._fitted_models.append((float(w), cloned))
        return self

    def predict(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if len(self._learners) == 1:
            return np.asarray(self._single.predict(x), dtype=np.float64)
        out = np.zeros(x.shape[0], dtype=np.float64)
        for w, model in self._fitted_models:
            out += w * np.asarray(model.predict(x), dtype=np.float64)
        return out

    @staticmethod
    def _clone_or_self(est: Any) -> Any:
        try:
            from sklearn.base import clone
            return clone(est)
        except Exception:
            import copy
            return copy.deepcopy(est)


def _extract_column(data: Any, col: str) -> npt.NDArray[Any]:
    """Extracts a 1D NumPy array from Polars, Pandas, or dict-like containers."""
    if hasattr(data, "get_column"):
        return data.get_column(col).to_numpy()
    if hasattr(data, "__getitem__"):
        series = data[col]
        return series.to_numpy() if hasattr(series, "to_numpy") else np.asarray(series)
    raise TypeError(f"Unsupported data container type: {type(data)!r}")


def _encode_factor_spec(data: Any, spec: str, valid_mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.uint32]:
    """Encodes single columns ('firm_id') or interactions ('industry#year') into dense 0..G-1 uint32."""
    parts = [p.strip() for p in spec.split("#") if p.strip()]
    if len(parts) == 1:
        raw = _extract_column(data, parts[0])[valid_mask]
        _, codes = np.unique(raw, return_inverse=True)
        return np.ascontiguousarray(codes, dtype=np.uint32)

    encoded_cols, radices = [], []
    for part in parts:
        raw = _extract_column(data, part)[valid_mask]
        uniques, codes = np.unique(raw, return_inverse=True)
        encoded_cols.append(codes.astype(np.uint64))
        radices.append(len(uniques))

    if math.prod(radices) < (1 << 62):
        packed = np.zeros_like(encoded_cols[0])
        stride = 1
        for codes, radix in zip(encoded_cols, radices):
            packed += codes * stride
            stride *= radix
        _, dense = np.unique(packed, return_inverse=True)
        return np.ascontiguousarray(dense, dtype=np.uint32)

    tuples = list(zip(*(c.tolist() for c in encoded_cols)))
    lookup: dict[tuple[int, ...], int] = {}
    out = np.empty(len(tuples), dtype=np.uint32)
    for i, key in enumerate(tuples):
        gid = lookup.get(key)
        if gid is None:
            gid = len(lookup)
            lookup[key] = gid
        out[i] = gid
    return out


def _resolve_learner_spec(spec: str | ElasticNetSpec | GbdtSpec | Any, offset: int, seed: int) -> tuple[str, Any]:
    if isinstance(spec, ElasticNetSpec):
        return "rust_elasticnet", spec.__dict__
    if isinstance(spec, GbdtSpec):
        return "rust_gbdt", spec.__dict__
    if isinstance(spec, str):
        if spec == "rust_lasso":
            return "rust_elasticnet", ElasticNetSpec(alpha=1.0).__dict__
        if spec == "rust_ridge":
            return "rust_elasticnet", ElasticNetSpec(alpha=0.0).__dict__
        if spec == "rust_elasticnet":
            return "rust_elasticnet", ElasticNetSpec(alpha=0.5).__dict__
        if spec == "rust_gbdt":
            return "rust_gbdt", GbdtSpec().__dict__
        raise ValueError(f"Unknown built-in Rust learner specification: {spec!r}")
    return "host", _HostLearnerAdapter(spec, seed=seed + offset)


def _normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


class PLPR:
    """Partially Linear Panel Regression (PLPR) with panel-native DML and multi-way VCE."""

    def __init__(
        self,
        data: Any,
        y: str,
        d: str,
        x: Sequence[str],
        fe: Sequence[str] | None = None,
        unit_id: str | None = None,
        time_id: str | None = None,
        fe_strategy: FeStrategyType = "cre",
        ml_y: str | ElasticNetSpec | GbdtSpec | Any = "rust_lasso",
        ml_d: str | ElasticNetSpec | GbdtSpec | Any = "rust_lasso",
        resampling: ResamplingType = "two_way_kfold",
        n_folds: int | tuple[int, int] = (5, 5),
        embargo: int = 0,
        vce: VceType = "cluster",
        cluster: Sequence[str] | None = None,
        kernel: Literal["bartlett", "parzen"] = "bartlett",
        bandwidth: int | Literal["auto", "andrews", "nw94"] = "nw94",
        jackknife_bias_correct: bool = False,
        n_reps: int = 1,
        seed: int = 42,
    ) -> None:
        self.data, self.y_col, self.d_col, self.x_cols = data, y, d, list(x)
        self.fe_cols = list(fe) if fe is not None else []
        self.fe_strategy, self.ml_y, self.ml_d = fe_strategy, ml_y, ml_d
        self.resampling, self.n_folds, self.embargo = resampling, n_folds, embargo
        self.vce, self.cluster_cols = vce, list(cluster) if cluster is not None else []
        self.kernel, self.bandwidth = kernel, bandwidth
        self.jackknife_bias_correct = bool(jackknife_bias_correct)
        self.n_reps, self.seed = n_reps, seed
        self._data = data
        self.x = self.x_cols

        main_fes = [f for f in self.fe_cols if "#" not in f]
        self.unit_col = unit_id or (main_fes[0] if len(main_fes) >= 1 else None)
        self.time_col = time_id or (main_fes[1] if len(main_fes) >= 2 else None)
        if self.unit_col is None or self.time_col is None:
            raise ValueError("Specify `unit_id` and `time_id` or pass >= 2 main terms in `fe`.")
        self._raw_res: Any = None
        self._boot_res: Any = None
        self._diag_res: dict[str, Any] | None = None
        self._fitted = False

    def _require_fitted(self) -> None:
        if not self._fitted or self._raw_res is None:
            raise RuntimeError("Call .fit() before accessing estimated results.")

    @property
    def theta(self) -> float:
        self._require_fitted()
        return float(self._raw_res.theta)

    @property
    def se(self) -> float:
        self._require_fitted()
        return float(self._raw_res.se)

    @property
    def y_tilde_(self) -> npt.NDArray[np.float64]:
        self._require_fitted()
        return np.asarray(self._raw_res.y_tilde, dtype=np.float64)

    @property
    def d_tilde_(self) -> npt.NDArray[np.float64]:
        self._require_fitted()
        return np.asarray(self._raw_res.d_tilde, dtype=np.float64)

    def _prepare_arrays(self) -> dict[str, Any]:
        y_raw = np.asarray(_extract_column(self.data, self.y_col), dtype=np.float64)
        d_raw = np.asarray(_extract_column(self.data, self.d_col), dtype=np.float64)
        x_raw = (
            np.column_stack([np.asarray(_extract_column(self.data, c), dtype=np.float64) for c in self.x_cols])
            if self.x_cols
            else np.empty((len(y_raw), 0), dtype=np.float64)
        )
        valid = np.isfinite(y_raw) & np.isfinite(d_raw) & (np.all(np.isfinite(x_raw), axis=1) if x_raw.shape[1] else True)
        valid_indices = np.flatnonzero(valid).astype(np.int64)

        unit_codes = _encode_factor_spec(self.data, self.unit_col, valid)
        time_codes = _encode_factor_spec(self.data, self.time_col, valid)
        fe_groups = [_encode_factor_spec(self.data, spec, valid) for spec in self.fe_cols]
        cl_specs = self.cluster_cols if self.cluster_cols else [self.unit_col]
        clusters = [_encode_factor_spec(self.data, spec, valid) for spec in cl_specs]
        return {
            "y": np.ascontiguousarray(y_raw[valid], dtype=np.float64),
            "d": np.ascontiguousarray(d_raw[valid], dtype=np.float64),
            "x": np.ascontiguousarray(x_raw[valid], dtype=np.float64),
            "unit_id": unit_codes,
            "time_id": time_codes,
            "fe_groups": fe_groups,
            "clusters": clusters,
            "valid_indices": valid_indices,
        }

    def fit(self) -> "PLPR":
        arrays = self._prepare_arrays()
        kind_y, obj_y = _resolve_learner_spec(self.ml_y, offset=11, seed=self.seed)
        kind_d, obj_d = _resolve_learner_spec(self.ml_d, offset=29, seed=self.seed)
        k_unit, k_time = self.n_folds if isinstance(self.n_folds, tuple) else (int(self.n_folds), int(self.n_folds))
        config = {
            "fe_strategy": self.fe_strategy,
            "resampling": self.resampling,
            "k_unit": k_unit,
            "k_time": k_time,
            "embargo": self.embargo,
            "vce": self.vce,
            "kernel": self.kernel,
            "bandwidth": self.bandwidth,
            "jackknife_bias_correct": self.jackknife_bias_correct,
            "n_reps": self.n_reps,
            "seed": self.seed,
            "learner_y_kind": kind_y,
            "learner_d_kind": kind_d,
            "enet_y": obj_y if isinstance(obj_y, dict) else None,
            "enet_d": obj_d if isinstance(obj_d, dict) else None,
        }
        self._arrays = arrays
        self._source_indices = arrays["valid_indices"]
        self._unit_id = arrays["unit_id"]
        self._time_id = arrays["time_id"]
        self._clusters = arrays["clusters"]
        self._raw_res = _rs.fit_plpr_py(
            y=arrays["y"],
            d=arrays["d"],
            x=arrays["x"],
            unit_id=arrays["unit_id"],
            time_id=arrays["time_id"],
            fe_groups=arrays["fe_groups"],
            clusters=arrays["clusters"],
            ml_y=None if kind_y != "host" else obj_y,
            ml_d=None if kind_d != "host" else obj_d,
            config=config,
        )
        self._fitted = True
        return self

    def bootstrap(
        self,
        n_boot: int = 2000,
        weights: Literal["mammen", "rademacher"] = "mammen",
        alpha: float = 0.05,
        seed: int | None = None,
    ) -> "PLPR":
        self._require_fitted()
        self._boot_res = _rs.wild_bootstrap_plpr_py(
            plpr_result=self._raw_res,
            clusters=self._arrays["clusters"],
            n_boot=n_boot,
            weights=weights,
            alpha=alpha,
            seed=self.seed + 101 if seed is None else int(seed),
        )
        return self

    def sensitivity(
        self,
        r2_y: float = 0.05,
        r2_d: float = 0.05,
        theta_null: float = 0.0,
        alpha: float = 0.05,
    ) -> dict[str, float]:
        self._require_fitted()
        return _rs.ovb_sensitivity_plpr_py(
            plpr_result=self._raw_res,
            clusters=self._arrays["clusters"],
            r2_y=r2_y,
            r2_d=r2_d,
            theta_null=theta_null,
            alpha=alpha,
        )

    def benchmark_sensitivity(
        self,
        restricted_model: "PLPR",
        mult_y: float = 1.0,
        mult_d: float = 1.0,
        theta_null: float = 0.0,
        alpha: float = 0.05,
    ) -> dict[str, float]:
        self._require_fitted()
        restricted_model._require_fitted()
        return _rs.ovb_sensitivity_benchmark_py(
            full_res=self._raw_res,
            rest_res=restricted_model._raw_res,
            clusters=self._arrays["clusters"],
            mult_y=float(mult_y),
            mult_d=float(mult_d),
            theta_null=float(theta_null),
            alpha=float(alpha),
        )

    def sensitivity_contour(
        self,
        grid_y: Sequence[float] | npt.NDArray[np.float64],
        grid_d: Sequence[float] | npt.NDArray[np.float64],
        theta_null: float = 0.0,
        alpha: float = 0.05,
    ) -> npt.NDArray[np.float64]:
        self._require_fitted()
        return np.asarray(
            _rs.ovb_sensitivity_contour_py(
                plpr_result=self._raw_res,
                clusters=self._arrays["clusters"],
                grid_y=np.ascontiguousarray(grid_y, dtype=np.float64),
                grid_d=np.ascontiguousarray(grid_d, dtype=np.float64),
                theta_null=float(theta_null),
                alpha=float(alpha),
            ),
            dtype=np.float64,
        )

    def diagnostics(self) -> dict[str, Any]:
        self._require_fitted()
        if self._diag_res is None:
            self._diag_res = _rs.diagnostics_plpr_py(
                plpr_result=self._raw_res,
                y=self._arrays["y"],
                d=self._arrays["d"],
                unit_id=self._arrays["unit_id"],
                time_id=self._arrays["time_id"],
                seed=self.seed,
            )
        return self._diag_res

    def conley_vce(
        self,
        lat: str,
        lon: str,
        cutoff_km: float = 250.0,
        within_period: bool = True,
        df_absorbed: int = 1,
    ) -> dict[str, Any]:
        self._require_fitted()
        idx = self._source_indices
        lat_arr = np.ascontiguousarray(np.asarray(_extract_column(self.data, lat), dtype=np.float64)[idx], dtype=np.float64)
        lon_arr = np.ascontiguousarray(np.asarray(_extract_column(self.data, lon), dtype=np.float64)[idx], dtype=np.float64)
        res = _rs.conley_vce_plpr_py(
            plpr_result=self._raw_res,
            lat=lat_arr,
            lon=lon_arr,
            time_id=self._arrays["time_id"] if within_period else None,
            cutoff_km=float(cutoff_km),
            df_absorbed=int(df_absorbed),
        )
        se = float(res["se"])
        t_stat = self.theta / se if se > 0 else 0.0
        return {
            "theta": self.theta,
            "se": se,
            "t_stat": t_stat,
            "p_value": _normal_two_sided_p(t_stat),
            "ci_lower": self.theta - 1.959963984540054 * se,
            "ci_upper": self.theta + 1.959963984540054 * se,
            "active_pairs": int(res["active_pairs"]),
            "psd_adjusted": bool(res["psd_adjusted"]),
        }

    def dyadic_vce(
        self,
        origin_id: str,
        dest_id: str,
        df_absorbed: int = 1,
    ) -> dict[str, Any]:
        self._require_fitted()
        valid = np.zeros(len(_extract_column(self.data, origin_id)), dtype=bool)
        valid[self._source_indices] = True
        o_codes = _encode_factor_spec(self.data, origin_id, valid)
        d_codes = _encode_factor_spec(self.data, dest_id, valid)
        res = _rs.dyadic_vce_plpr_py(
            plpr_result=self._raw_res,
            origin_id=o_codes,
            dest_id=d_codes,
            df_absorbed=int(df_absorbed),
        )
        se = float(res["se"])
        t_stat = self.theta / se if se > 0 else 0.0
        return {
            "theta": self.theta,
            "se": se,
            "t_stat": t_stat,
            "p_value": _normal_two_sided_p(t_stat),
            "ci_lower": self.theta - 1.959963984540054 * se,
            "ci_upper": self.theta + 1.959963984540054 * se,
            "active_pairs": int(res["active_pairs"]),
            "psd_adjusted": bool(res["psd_adjusted"]),
        }

    def summary(self) -> PLPRSummary:
        self._require_fitted()
        t_stat = self.theta / self.se if self.se > 0 else 0.0
        p_val = _normal_two_sided_p(t_stat)
        boot_lo = float(self._boot_res.pt_lower[0]) if self._boot_res is not None else None
        boot_hi = float(self._boot_res.pt_upper[0]) if self._boot_res is not None else None
        return PLPRSummary(
            estimator="PLPR",
            theta=self.theta,
            se=self.se,
            t_stat=t_stat,
            p_value=p_val,
            ci_lower=self.theta - 1.959963984540054 * self.se,
            ci_upper=self.theta + 1.959963984540054 * self.se,
            n_obs=int(len(self._arrays["y"])),
            min_clusters=int(self._raw_res.min_clusters),
            r2_y=float(self._raw_res.r2_y),
            r2_d=float(self._raw_res.r2_d),
            rmse_y=float(self._raw_res.rmse_y),
            rmse_d=float(self._raw_res.rmse_d),
            fe_strategy=self.fe_strategy,
            resampling=self.resampling,
            n_reps=self.n_reps,
            boot_ci_lower=boot_lo,
            boot_ci_upper=boot_hi,
        )


class LPDML(PLPR):
    """Dynamic Local Projection DML with simultaneous wild-bootstrap uniform confidence bands."""

    def __init__(
        self,
        *args: Any,
        max_horizon: int = 4,
        outcome_spec: Literal["long_difference", "level"] = "long_difference",
        auto_horizon_embargo: bool = True,
        n_boot: int = 2000,
        weights: Literal["mammen", "rademacher"] = "mammen",
        alpha: float = 0.05,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.max_horizon = int(max_horizon)
        self.outcome_spec = outcome_spec
        self.auto_horizon_embargo = bool(auto_horizon_embargo)
        self.n_boot = int(n_boot)
        self.weights = weights
        self.alpha = float(alpha)

    def fit(self) -> "LPDML":
        arrays = self._prepare_arrays()
        kind_y, obj_y = _resolve_learner_spec(self.ml_y, offset=11, seed=self.seed)
        kind_d, obj_d = _resolve_learner_spec(self.ml_d, offset=29, seed=self.seed)
        k_unit, k_time = self.n_folds if isinstance(self.n_folds, tuple) else (int(self.n_folds), int(self.n_folds))
        config = {
            "max_horizon": self.max_horizon,
            "outcome_spec": self.outcome_spec,
            "auto_horizon_embargo": self.auto_horizon_embargo,
            "fe_strategy": self.fe_strategy,
            "resampling": self.resampling,
            "k_unit": k_unit,
            "k_time": k_time,
            "embargo": self.embargo,
            "n_reps": self.n_reps,
            "n_boot": self.n_boot,
            "weights": self.weights,
            "alpha": self.alpha,
            "seed": self.seed,
            "learner_y_kind": kind_y,
            "learner_d_kind": kind_d,
            "enet_y": obj_y if isinstance(obj_y, dict) else None,
            "enet_d": obj_d if isinstance(obj_d, dict) else None,
        }
        self._arrays = arrays
        self._source_indices = arrays["valid_indices"]
        self._unit_id = arrays["unit_id"]
        self._time_id = arrays["time_id"]
        self._clusters = arrays["clusters"]
        self._raw_res = _rs.fit_lpdml_py(
            y=arrays["y"],
            d=arrays["d"],
            x=arrays["x"],
            unit_id=arrays["unit_id"],
            time_id=arrays["time_id"],
            fe_groups=arrays["fe_groups"],
            clusters=arrays["clusters"],
            ml_y=None if kind_y != "host" else obj_y,
            ml_d=None if kind_d != "host" else obj_d,
            config=config,
        )
        self._fitted = True
        return self


class PLPIV:
    """Partially Linear Panel Instrumental Variables (PLPIV) with weak-IV Anderson-Rubin inference."""

    def __init__(
        self,
        data: Any,
        y: str,
        d: str,
        x: Sequence[str],
        z: Sequence[str],
        fe: Sequence[str] | None = None,
        unit_id: str | None = None,
        time_id: str | None = None,
        fe_strategy: Literal["within", "cre", "cre_twoway", "none"] = "within",
        ml_y: str | ElasticNetSpec | GbdtSpec | Any = "rust_lasso",
        ml_d: str | ElasticNetSpec | GbdtSpec | Any = "rust_lasso",
        ml_z: str | ElasticNetSpec | GbdtSpec | Any = "rust_lasso",
        resampling: ResamplingType = "two_way_kfold",
        n_folds: int | tuple[int, int] = (5, 5),
        embargo: int = 0,
        cluster: Sequence[str] | None = None,
        null_theta: float = 0.0,
        n_reps: int = 1,
        seed: int = 42,
    ) -> None:
        self.data = data
        self.y_col, self.d_col = y, d
        self.x_cols, self.z_cols = list(x), list(z)
        self.fe_cols = list(fe) if fe is not None else []
        self.fe_strategy = fe_strategy
        self.ml_y, self.ml_d, self.ml_z = ml_y, ml_d, ml_z
        self.resampling, self.n_folds, self.embargo = resampling, n_folds, embargo
        self.cluster_cols = list(cluster) if cluster is not None else []
        self.null_theta, self.n_reps, self.seed = float(null_theta), int(n_reps), int(seed)
        main_fes = [f for f in self.fe_cols if "#" not in f]
        self.unit_col = unit_id or (main_fes[0] if len(main_fes) >= 1 else None)
        self.time_col = time_id or (main_fes[1] if len(main_fes) >= 2 else None)
        if self.unit_col is None or self.time_col is None:
            raise ValueError("Specify `unit_id` and `time_id` or pass >= 2 main terms in `fe`.")
        self._raw_res: Any = None
        self._fitted = False

    def fit(self) -> "PLPIV":
        y_raw = np.asarray(_extract_column(self.data, self.y_col), dtype=np.float64)
        d_raw = np.asarray(_extract_column(self.data, self.d_col), dtype=np.float64)
        x_raw = (
            np.column_stack([np.asarray(_extract_column(self.data, c), dtype=np.float64) for c in self.x_cols])
            if self.x_cols
            else np.empty((len(y_raw), 0), dtype=np.float64)
        )
        z_raw = np.column_stack([np.asarray(_extract_column(self.data, c), dtype=np.float64) for c in self.z_cols])
        valid = (
            np.isfinite(y_raw)
            & np.isfinite(d_raw)
            & np.all(np.isfinite(z_raw), axis=1)
            & (np.all(np.isfinite(x_raw), axis=1) if x_raw.shape[1] else True)
        )
        valid_indices = np.flatnonzero(valid).astype(np.int64)
        unit_codes = _encode_factor_spec(self.data, self.unit_col, valid)
        time_codes = _encode_factor_spec(self.data, self.time_col, valid)
        fe_groups = [_encode_factor_spec(self.data, spec, valid) for spec in self.fe_cols]
        cl_specs = self.cluster_cols if self.cluster_cols else [self.unit_col]
        clusters = [_encode_factor_spec(self.data, spec, valid) for spec in cl_specs]

        kind_y, obj_y = _resolve_learner_spec(self.ml_y, 11, self.seed)
        kind_d, obj_d = _resolve_learner_spec(self.ml_d, 29, self.seed)
        kind_z, obj_z = _resolve_learner_spec(self.ml_z, 47, self.seed)
        k_unit, k_time = self.n_folds if isinstance(self.n_folds, tuple) else (int(self.n_folds), int(self.n_folds))
        config = {
            "fe_strategy": self.fe_strategy,
            "resampling": self.resampling,
            "k_unit": k_unit,
            "k_time": k_time,
            "embargo": self.embargo,
            "n_reps": self.n_reps,
            "null_theta": self.null_theta,
            "seed": self.seed,
            "learner_y_kind": kind_y,
            "learner_d_kind": kind_d,
            "learner_z_kind": kind_z,
            "enet_y": obj_y if isinstance(obj_y, dict) else None,
            "enet_d": obj_d if isinstance(obj_d, dict) else None,
            "enet_z": obj_z if isinstance(obj_z, dict) else None,
        }
        self._source_indices = valid_indices
        self._unit_id = unit_codes
        self._time_id = time_codes
        self._clusters = clusters
        self._raw_res = _rs.fit_plpiv_py(
            y=np.ascontiguousarray(y_raw[valid], dtype=np.float64),
            d=np.ascontiguousarray(d_raw[valid], dtype=np.float64),
            x=np.ascontiguousarray(x_raw[valid], dtype=np.float64),
            z=np.ascontiguousarray(z_raw[valid], dtype=np.float64),
            unit_id=unit_codes,
            time_id=time_codes,
            fe_groups=fe_groups,
            clusters=clusters,
            ml_y=None if kind_y != "host" else obj_y,
            ml_d=None if kind_d != "host" else obj_d,
            ml_z=None if kind_z != "host" else obj_z,
            config=config,
        )
        self._fitted = True
        return self

    @property
    def theta(self) -> float:
        return float(self._raw_res.theta)

    @property
    def se(self) -> float:
        return float(self._raw_res.se)

    @property
    def first_stage_f(self) -> float:
        return float(self._raw_res.first_stage_f)

    @property
    def ar_p_value(self) -> float:
        return float(self._raw_res.ar_p_value)

    @property
    def y_tilde_(self) -> npt.NDArray[np.float64]:
        return np.asarray(self._raw_res.y_tilde, dtype=np.float64)

    @property
    def d_tilde_(self) -> npt.NDArray[np.float64]:
        return np.asarray(self._raw_res.d_tilde, dtype=np.float64)


class IRM:
    """Interactive Regression Model (IRM) for binary treatments (ATE / ATT) with CRE support."""

    def __init__(
        self,
        data: Any,
        y: str,
        d: str,
        x: Sequence[str],
        unit_id: str,
        time_id: str,
        fe_strategy: Literal["cre", "none"] = "cre",
        estimand: Literal["ate", "att"] = "ate",
        ml_g0: str | ElasticNetSpec | GbdtSpec | Any = "rust_gbdt",
        ml_g1: str | ElasticNetSpec | GbdtSpec | Any = "rust_gbdt",
        ml_m: str | ElasticNetSpec | GbdtSpec | Any = "rust_lasso",
        resampling: ResamplingType = "unit_kfold",
        n_folds: int | tuple[int, int] = 5,
        embargo: int = 0,
        cluster: Sequence[str] | None = None,
        trimming_threshold: float = 0.01,
        normalize_ipw: bool = True,
        n_reps: int = 1,
        seed: int = 42,
    ) -> None:
        self.data = data
        self._data = data
        self.y_col, self.d_col, self.x_cols = y, d, list(x)
        self.x = self.x_cols
        self.unit_col, self.time_col = unit_id, time_id
        self.fe_strategy, self.estimand = fe_strategy, estimand
        self.ml_g0, self.ml_g1, self.ml_m = ml_g0, ml_g1, ml_m
        self.resampling, self.n_folds, self.embargo = resampling, n_folds, embargo
        self.cluster_cols = list(cluster) if cluster is not None else [unit_id]
        self.trimming_threshold = float(trimming_threshold)
        self.normalize_ipw = bool(normalize_ipw)
        self.n_reps, self.seed = int(n_reps), int(seed)
        self._raw_res: Any = None
        self._fitted = False

    def fit(self) -> "IRM":
        y_raw = np.asarray(_extract_column(self.data, self.y_col), dtype=np.float64)
        d_raw = np.asarray(_extract_column(self.data, self.d_col), dtype=np.float64)
        x_raw = (
            np.column_stack([np.asarray(_extract_column(self.data, c), dtype=np.float64) for c in self.x_cols])
            if self.x_cols
            else np.empty((len(y_raw), 0), dtype=np.float64)
        )
        valid = np.isfinite(y_raw) & np.isfinite(d_raw) & (np.all(np.isfinite(x_raw), axis=1) if x_raw.shape[1] else True)
        valid_indices = np.flatnonzero(valid).astype(np.int64)
        unit_codes = _encode_factor_spec(self.data, self.unit_col, valid)
        time_codes = _encode_factor_spec(self.data, self.time_col, valid)
        clusters = [_encode_factor_spec(self.data, spec, valid) for spec in self.cluster_cols]

        kg0, og0 = _resolve_learner_spec(self.ml_g0, 11, self.seed)
        kg1, og1 = _resolve_learner_spec(self.ml_g1, 23, self.seed)
        km, om = _resolve_learner_spec(self.ml_m, 37, self.seed)
        k_unit, k_time = self.n_folds if isinstance(self.n_folds, tuple) else (int(self.n_folds), int(self.n_folds))
        config = {
            "fe_strategy": self.fe_strategy,
            "estimand": self.estimand,
            "resampling": self.resampling,
            "k_unit": k_unit,
            "k_time": k_time,
            "embargo": self.embargo,
            "n_reps": self.n_reps,
            "trimming_threshold": self.trimming_threshold,
            "normalize_ipw": self.normalize_ipw,
            "seed": self.seed,
            "learner_g0_kind": kg0,
            "learner_g1_kind": kg1,
            "learner_m_kind": km,
            "enet_g0": og0 if isinstance(og0, dict) else None,
            "enet_g1": og1 if isinstance(og1, dict) else None,
            "enet_m": om if isinstance(om, dict) else None,
        }
        self._source_indices = valid_indices
        self._unit_id = unit_codes
        self._time_id = time_codes
        self._clusters = clusters
        self._raw_res = _rs.fit_irm_py(
            y=np.ascontiguousarray(y_raw[valid], dtype=np.float64),
            d=np.ascontiguousarray(d_raw[valid], dtype=np.float64),
            x=np.ascontiguousarray(x_raw[valid], dtype=np.float64),
            unit_id=unit_codes,
            time_id=time_codes,
            clusters=clusters,
            ml_g0=None if kg0 != "host" else og0,
            ml_g1=None if kg1 != "host" else og1,
            ml_m=None if km != "host" else om,
            config=config,
        )
        self._fitted = True
        return self

    @property
    def theta(self) -> float:
        return float(self._raw_res.theta)

    @property
    def se(self) -> float:
        return float(self._raw_res.se)

    @property
    def pseudo_outcomes_(self) -> npt.NDArray[np.float64]:
        return np.asarray(self._raw_res.pseudo_outcomes, dtype=np.float64)


class StaggeredDiD:
    """Staggered-Adoption Doubly Robust Event-Study DML with simultaneous sup-t bands."""

    def __init__(
        self,
        data: Any,
        y: str,
        d: str,
        x: Sequence[str],
        unit_id: str,
        time_id: str,
        cohort_id: str,
        control_group: Literal["never_treated", "not_yet_treated"] = "not_yet_treated",
        min_event_time: int = -4,
        max_event_time: int = 6,
        ml_m: str | ElasticNetSpec | GbdtSpec | Any = "rust_lasso",
        ml_p: str | ElasticNetSpec | GbdtSpec | Any = "rust_lasso",
        k_unit_folds: int = 4,
        n_boot: int = 1000,
        weights: Literal["mammen", "rademacher"] = "mammen",
        alpha: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.data = data
        self.y_col, self.d_col, self.x_cols = y, d, list(x)
        self.unit_col, self.time_col, self.cohort_col = unit_id, time_id, cohort_id
        self.control_group = control_group
        self.min_event_time, self.max_event_time = int(min_event_time), int(max_event_time)
        self.ml_m, self.ml_p = ml_m, ml_p
        self.k_unit_folds = int(k_unit_folds)
        self.n_boot, self.weights, self.alpha, self.seed = int(n_boot), weights, float(alpha), int(seed)
        self._raw_res: Any = None
        self._fitted = False

    def fit(self) -> "StaggeredDiD":
        y_raw = np.asarray(_extract_column(self.data, self.y_col), dtype=np.float64)
        d_raw = np.asarray(_extract_column(self.data, self.d_col), dtype=np.float64)
        c_raw = np.asarray(_extract_column(self.data, self.cohort_col), dtype=np.uint32)
        x_raw = (
            np.column_stack([np.asarray(_extract_column(self.data, c), dtype=np.float64) for c in self.x_cols])
            if self.x_cols
            else np.empty((len(y_raw), 0), dtype=np.float64)
        )
        valid = np.isfinite(y_raw) & np.isfinite(d_raw) & (np.all(np.isfinite(x_raw), axis=1) if x_raw.shape[1] else True)
        unit_codes = _encode_factor_spec(self.data, self.unit_col, valid)
        time_codes = _encode_factor_spec(self.data, self.time_col, valid)

        km, om = _resolve_learner_spec(self.ml_m, 11, self.seed)
        kp, op = _resolve_learner_spec(self.ml_p, 29, self.seed)
        config = {
            "control_group": self.control_group,
            "min_event_time": self.min_event_time,
            "max_event_time": self.max_event_time,
            "k_unit_folds": self.k_unit_folds,
            "n_boot": self.n_boot,
            "weights": self.weights,
            "alpha": self.alpha,
            "seed": self.seed,
            "learner_m_kind": km,
            "learner_p_kind": kp,
            "enet_m": om if isinstance(om, dict) else None,
            "enet_p": op if isinstance(op, dict) else None,
        }
        self._raw_res = _rs.fit_staggered_did_py(
            y=np.ascontiguousarray(y_raw[valid], dtype=np.float64),
            d=np.ascontiguousarray(d_raw[valid], dtype=np.float64),
            x=np.ascontiguousarray(x_raw[valid], dtype=np.float64),
            unit_id=unit_codes,
            time_id=time_codes,
            cohort_id=np.ascontiguousarray(c_raw[valid], dtype=np.uint32),
            clusters=[unit_codes],
            ml_m=None if km != "host" else om,
            ml_p=None if kp != "host" else op,
            config=config,
        )
        self._fitted = True
        return self

    @property
    def overall_att(self) -> float:
        return float(self._raw_res.overall_att)

    @property
    def overall_se(self) -> float:
        return float(self._raw_res.overall_se)

    @property
    def pretrend_p_value(self) -> float:
        return float(self._raw_res.pretrend_p_value)

    def event_study_dataframe(self) -> Any:
        import pandas as pd

        return pd.DataFrame({
            "event_time": self._raw_res.event_times,
            "att": self._raw_res.event_att,
            "se": self._raw_res.event_se,
            "pt_lower": self._raw_res.pt_lower,
            "pt_upper": self._raw_res.pt_upper,
            "sim_lower": self._raw_res.sim_lower,
            "sim_upper": self._raw_res.sim_upper,
        })


class ABDML:
    """Dynamic Panel DML with Arellano-Bover (1995) Forward Orthogonal Deviations (FOD)."""

    def __init__(
        self,
        data: Any,
        y: str,
        d: str,
        x: Sequence[str],
        unit_id: str,
        time_id: str,
        n_lags: int = 1,
        include_lagged_y: bool = False,
        absorb_time_fe: bool = True,
        ml_y: str | ElasticNetSpec | GbdtSpec | Any = "rust_lasso",
        ml_d: str | ElasticNetSpec | GbdtSpec | Any = "rust_lasso",
        ml_z: str | ElasticNetSpec | GbdtSpec | Any = "rust_lasso",
        k_unit_folds: int = 5,
        cluster: Sequence[str] | None = None,
        null_theta: float = 0.0,
        n_reps: int = 1,
        seed: int = 42,
    ) -> None:
        self.data = data
        self.y_col, self.d_col, self.x_cols = y, d, list(x)
        self.unit_col, self.time_col = unit_id, time_id
        self.n_lags = int(n_lags)
        self.include_lagged_y = bool(include_lagged_y)
        self.absorb_time_fe = bool(absorb_time_fe)
        self.ml_y, self.ml_d, self.ml_z = ml_y, ml_d, ml_z
        self.k_unit_folds = int(k_unit_folds)
        self.cluster_cols = list(cluster) if cluster is not None else [unit_id, time_id]
        self.null_theta, self.n_reps, self.seed = float(null_theta), int(n_reps), int(seed)
        self._raw_res: Any = None
        self._fitted = False

    def fit(self) -> "ABDML":
        y_raw = np.asarray(_extract_column(self.data, self.y_col), dtype=np.float64)
        d_raw = np.asarray(_extract_column(self.data, self.d_col), dtype=np.float64)
        x_raw = (
            np.column_stack([np.asarray(_extract_column(self.data, c), dtype=np.float64) for c in self.x_cols])
            if self.x_cols
            else np.empty((len(y_raw), 0), dtype=np.float64)
        )
        valid = np.isfinite(y_raw) & np.isfinite(d_raw) & (np.all(np.isfinite(x_raw), axis=1) if x_raw.shape[1] else True)
        unit_codes = _encode_factor_spec(self.data, self.unit_col, valid)
        time_codes = _encode_factor_spec(self.data, self.time_col, valid)
        clusters = [_encode_factor_spec(self.data, spec, valid) for spec in self.cluster_cols]

        ky, oy = _resolve_learner_spec(self.ml_y, 11, self.seed)
        kd, od = _resolve_learner_spec(self.ml_d, 29, self.seed)
        kz, oz = _resolve_learner_spec(self.ml_z, 47, self.seed)
        config = {
            "n_lags": self.n_lags,
            "include_lagged_y": self.include_lagged_y,
            "absorb_time_fe": self.absorb_time_fe,
            "k_unit_folds": self.k_unit_folds,
            "n_reps": self.n_reps,
            "null_theta": self.null_theta,
            "seed": self.seed,
            "learner_y_kind": ky,
            "learner_d_kind": kd,
            "learner_z_kind": kz,
            "enet_y": oy if isinstance(oy, dict) else None,
            "enet_d": od if isinstance(od, dict) else None,
            "enet_z": oz if isinstance(oz, dict) else None,
        }
        self._raw_res = _rs.fit_abdml_py(
            y=np.ascontiguousarray(y_raw[valid], dtype=np.float64),
            d=np.ascontiguousarray(d_raw[valid], dtype=np.float64),
            x=np.ascontiguousarray(x_raw[valid], dtype=np.float64),
            unit_id=unit_codes,
            time_id=time_codes,
            clusters=clusters,
            ml_y=None if ky != "host" else oy,
            ml_d=None if kd != "host" else od,
            ml_z=None if kz != "host" else oz,
            config=config,
        )
        self._fitted = True
        return self

    @property
    def theta(self) -> float:
        return float(self._raw_res.theta)

    @property
    def se(self) -> float:
        return float(self._raw_res.se)

    @property
    def first_stage_f(self) -> float:
        return float(self._raw_res.first_stage_f)

    @property
    def ar_p_value(self) -> float:
        return float(self._raw_res.ar_p_value)

    @property
    def n_obs(self) -> int:
        return int(self._raw_res.n_obs)

    def summary(self) -> str:
        return (
            f"PanelDML: ABDML (Helmert FOD) Summary\n"
            f"  theta = {self.theta:.6f}  (SE = {self.se:.6f}, First-Stage F = {self.first_stage_f:.2f}, AR p = {self.ar_p_value:.4g})\n"
            f"  n_obs (post-FOD) = {self.n_obs}"
        )


class PPML_DML:
    """Zero-preserving High-Dimensional Fixed Effects Poisson Pseudo-Maximum Likelihood DML."""

    def __init__(
        self,
        data: Any,
        y: str,
        d: str,
        x: Sequence[str],
        fe: Sequence[str] | None = None,
        unit_id: str | None = None,
        time_id: str | None = None,
        ml_y: Any = "rust_lasso",
        ml_d: Any = "rust_lasso",
        resampling: ResamplingType = "unit_kfold",
        n_folds: int | tuple[int, int] = 5,
        embargo: int = 0,
        cluster: Sequence[str] | None = None,
        n_reps: int = 1,
        seed: int = 42,
    ) -> None:
        self.data = data
        self.y_col, self.d_col, self.x_cols = y, d, list(x)
        self.fe_specs = list(fe) if fe is not None else [unit_id or "unit_id", time_id or "time_id"]
        self.unit_col = unit_id or self.fe_specs[0]
        self.time_col = time_id or self.fe_specs[-1]
        self.ml_y, self.ml_d = ml_y, ml_d
        self.resampling = resampling
        self.n_folds, self.embargo = n_folds, int(embargo)
        self.cluster_cols = list(cluster) if cluster is not None else [self.unit_col, self.time_col]
        self.n_reps, self.seed = int(n_reps), int(seed)
        self._raw_res: Any = None
        self._fitted = False

    def fit(self) -> "PPML_DML":
        y_raw = np.asarray(_extract_column(self.data, self.y_col), dtype=np.float64)
        d_raw = np.asarray(_extract_column(self.data, self.d_col), dtype=np.float64)
        x_raw = (
            np.column_stack([np.asarray(_extract_column(self.data, c), dtype=np.float64) for c in self.x_cols])
            if self.x_cols
            else np.empty((len(y_raw), 0), dtype=np.float64)
        )
        valid = np.isfinite(y_raw) & np.isfinite(d_raw) & (np.all(np.isfinite(x_raw), axis=1) if x_raw.shape[1] else True)
        unit_codes = _encode_factor_spec(self.data, self.unit_col, valid)
        time_codes = _encode_factor_spec(self.data, self.time_col, valid)
        fe_groups = [_encode_factor_spec(self.data, spec, valid) for spec in self.fe_specs]
        clusters = [_encode_factor_spec(self.data, spec, valid) for spec in self.cluster_cols]
        k_u, k_t = (self.n_folds, self.n_folds) if isinstance(self.n_folds, int) else tuple(self.n_folds)

        ky, oy = _resolve_learner_spec(self.ml_y, 11, self.seed)
        kd, od = _resolve_learner_spec(self.ml_d, 29, self.seed)
        config = {
            "resampling": self.resampling,
            "k_unit": int(k_u),
            "k_time": int(k_t),
            "embargo": self.embargo,
            "n_reps": self.n_reps,
            "seed": self.seed,
            "learner_y_kind": ky,
            "learner_d_kind": kd,
            "enet_y": oy if isinstance(oy, dict) else None,
            "enet_d": od if isinstance(od, dict) else None,
        }
        self._raw_res = _rs.fit_ppml_py(
            y=np.ascontiguousarray(y_raw[valid], dtype=np.float64),
            d=np.ascontiguousarray(d_raw[valid], dtype=np.float64),
            x=np.ascontiguousarray(x_raw[valid], dtype=np.float64),
            unit_id=unit_codes,
            time_id=time_codes,
            fe_groups=fe_groups,
            clusters=clusters,
            ml_y=None if ky != "host" else oy,
            ml_d=None if kd != "host" else od,
            config=config,
        )
        self._fitted = True
        return self

    @property
    def theta(self) -> float:
        return float(self._raw_res.theta)

    @property
    def se(self) -> float:
        return float(self._raw_res.se)

    @property
    def n_zeros(self) -> int:
        return int(self._raw_res.n_zeros)

    def summary(self) -> str:
        return (
            f"PanelDML: PPML_DML Summary\n"
            f"  theta = {self.theta:.6f}  (SE = {self.se:.6f}, n_obs = {self._raw_res.n_obs}, zeros = {self.n_zeros})"
        )


class IPCW_Panel:
    """Attrition-Robust Inverse Probability of Censoring Weighting Panel DML."""

    def __init__(
        self,
        data: Any,
        y: str,
        d: str,
        x: Sequence[str],
        observed: str,
        unit_id: str,
        time_id: str,
        fe: Sequence[str] | None = None,
        fe_strategy: Literal["within", "cre", "cre_twoway", "none"] = "cre",
        ml_y: Any = "rust_lasso",
        ml_d: Any = "rust_lasso",
        ml_s: Any = "rust_gbdt",
        resampling: ResamplingType = "unit_kfold",
        n_folds: int | tuple[int, int] = 5,
        embargo: int = 0,
        trimming: float = 0.05,
        cluster: Sequence[str] | None = None,
        n_reps: int = 1,
        seed: int = 42,
    ) -> None:
        self.data = data
        self.y_col, self.d_col, self.x_cols, self.obs_col = y, d, list(x), observed
        self.unit_col, self.time_col = unit_id, time_id
        self.fe_specs = list(fe) if fe is not None else [unit_id, time_id]
        self.fe_strategy = fe_strategy
        self.ml_y, self.ml_d, self.ml_s = ml_y, ml_d, ml_s
        self.resampling = resampling
        self.n_folds, self.embargo = n_folds, int(embargo)
        self.trimming = float(trimming)
        self.cluster_cols = list(cluster) if cluster is not None else [unit_id, time_id]
        self.n_reps, self.seed = int(n_reps), int(seed)
        self._raw_res: Any = None
        self._fitted = False

    def fit(self) -> "IPCW_Panel":
        y_raw = np.asarray(_extract_column(self.data, self.y_col), dtype=np.float64)
        d_raw = np.asarray(_extract_column(self.data, self.d_col), dtype=np.float64)
        obs_raw = np.asarray(_extract_column(self.data, self.obs_col), dtype=np.float64)
        x_raw = (
            np.column_stack([np.asarray(_extract_column(self.data, c), dtype=np.float64) for c in self.x_cols])
            if self.x_cols
            else np.empty((len(y_raw), 0), dtype=np.float64)
        )
        valid = np.isfinite(y_raw) & np.isfinite(d_raw) & np.isfinite(obs_raw) & (np.all(np.isfinite(x_raw), axis=1) if x_raw.shape[1] else True)
        unit_codes = _encode_factor_spec(self.data, self.unit_col, valid)
        time_codes = _encode_factor_spec(self.data, self.time_col, valid)
        fe_groups = [_encode_factor_spec(self.data, spec, valid) for spec in self.fe_specs]
        clusters = [_encode_factor_spec(self.data, spec, valid) for spec in self.cluster_cols]
        k_u, k_t = (self.n_folds, self.n_folds) if isinstance(self.n_folds, int) else tuple(self.n_folds)

        ky, oy = _resolve_learner_spec(self.ml_y, 11, self.seed)
        kd, od = _resolve_learner_spec(self.ml_d, 29, self.seed)
        ks, os_ = _resolve_learner_spec(self.ml_s, 43, self.seed)
        config = {
            "fe_strategy": self.fe_strategy,
            "resampling": self.resampling,
            "k_unit": int(k_u),
            "k_time": int(k_t),
            "embargo": self.embargo,
            "trimming_threshold": self.trimming,
            "n_reps": self.n_reps,
            "seed": self.seed,
            "learner_y_kind": ky,
            "learner_d_kind": kd,
            "learner_s_kind": ks,
            "enet_y": oy if isinstance(oy, dict) else None,
            "enet_d": od if isinstance(od, dict) else None,
            "enet_s": os_ if isinstance(os_, dict) else None,
        }
        self._raw_res = _rs.fit_ipcw_py(
            y=np.ascontiguousarray(y_raw[valid], dtype=np.float64),
            d=np.ascontiguousarray(d_raw[valid], dtype=np.float64),
            x=np.ascontiguousarray(x_raw[valid], dtype=np.float64),
            observed=np.ascontiguousarray(obs_raw[valid].astype(np.uint8)),
            unit_id=unit_codes,
            time_id=time_codes,
            fe_groups=fe_groups,
            clusters=clusters,
            ml_y=None if ky != "host" else oy,
            ml_d=None if kd != "host" else od,
            ml_s=None if ks != "host" else os_,
            config=config,
        )
        self._fitted = True
        return self

    @property
    def theta(self) -> float:
        return float(self._raw_res.theta)

    @property
    def se(self) -> float:
        return float(self._raw_res.se)

    @property
    def attrition_rate(self) -> float:
        return float(self._raw_res.attrition_rate)

    def summary(self) -> str:
        return (
            f"PanelDML: IPCW_Panel Summary\n"
            f"  theta = {self.theta:.6f}  (SE = {self.se:.6f}, attrition = {100.0 * self.attrition_rate:.1f}%)"
        )


# Public aliases matching cross-language documentation conventions
IRM_Panel = IRM
CSDML = StaggeredDiD
