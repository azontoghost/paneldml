export interface WrapperAlignmentRow {
  feature: string;
  python: string;
  r: string;
  stata: string;
}

export const WRAPPER_ALIGNMENT_ROWS: WrapperAlignmentRow[] = [
  {
    feature: 'Data Ingestion',
    python: 'Zero-copy Polars/Pandas column extraction + uint32 factor codes',
    r: 'Zero-copy SEXP vectors/matrices + 0-based integer factor codes',
    stata: 'Single-pass ColumnArena ingestion over if/in sample with 0-based long IDs',
  },
  {
    feature: 'Interaction Syntax',
    python: '"industry#year" in fe and cluster (mixed-radix uint64 packing)',
    r: 'industry^year or industry:year in 3-part fixest-style formula',
    stata: 'industry#year in absorb() and vce(cluster ...)',
  },
  {
    feature: 'Native Rust Learners',
    python: '"rust_lasso", "rust_elasticnet", ElasticNetSpec(...)',
    r: '"rust_lasso", "rust_elasticnet"',
    stata: 'mly(rust_lasso), mld(rust_elasticnet) via multi-threaded SPI',
  },
  {
    feature: 'Host ML & Stacking',
    python: 'Any sklearn/LightGBM/XGBoost estimator or list (Rust NNLS SuperLearner)',
    r: 'Any mlr3 LearnerRegr or list (Rust NNLS SuperLearner)',
    stata: 'Multi-learner Rust core + optional 2-phase pystacked/lassopack hook',
  },
  {
    feature: 'Post-Estimation',
    python: '.summary(), .bootstrap(), .sensitivity(), .diagnostics()',
    r: 'lpdml(), wild_bootstrap(), ovb_sensitivity(), panel_diagnostics() + S3 coef/vcov/confint/summary/ggplot2 plot',
    stata: 'Native ereturn post (margins, test, esttab) + rclass paneldml_cate / _sens / _diag',
  },
  {
    feature: 'CATE / GATES / CLAN',
    python: 'CATEPanel(model) -> .blp(), .gates(), .clan(), matplotlib .plot(ax=)',
    r: 'cate_blp(model, ~ mods), cate_gates(model), clan(gates), ggplot2 + patchwork',
    stata: 'paneldml_cate blp | gates (LAST_FIT cache + SF_vstore CLAN write-back)',
  },
];

export interface WrapperArtifactFile {
  id: string;
  category: 'wrappers' | 'r_postest' | 'cate' | 'postest' | 'dist';
  label: string;
  path: string;
  language: string;
  summary: string;
  code: string;
}

export const WRAPPER_ARTIFACT_FILES: WrapperArtifactFile[] = [
  // -------------------- HOST WRAPPERS & SPI SHIM --------------------
  {
    id: 'py_init',
    category: 'wrappers',
    label: 'Python Wrapper',
    path: 'python/paneldml/__init__.py',
    language: 'python',
    summary:
      'Polars/Pandas zero-copy wrapper with mixed-radix # interaction encoding, Rust NNLS SuperLearner stacking, PLPR/LPDML classes, and structured PLPRSummary.',
    code: `# python/paneldml/__init__.py
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import numpy.typing as npt

from paneldml import _paneldml_rs as _rs

__all__ = ["ElasticNetSpec", "PLPR", "LPDML", "PLPRSummary"]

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


@dataclass
class PLPRSummary:
    """Structured estimation summary returned by \`model.summary()\`."""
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

        # Out-of-fold meta-features passed to Rust NNLS simplex solver for SuperLearner stacking.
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
    if hasattr(data, "get_column"):  # Polars DataFrame
        return data.get_column(col).to_numpy()
    if hasattr(data, "__getitem__"):  # Pandas DataFrame or mapping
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
        ml_y: str | ElasticNetSpec | Any = "rust_lasso",
        ml_d: str | ElasticNetSpec | Any = "rust_lasso",
        resampling: ResamplingType = "two_way_kfold",
        n_folds: int | tuple[int, int] = (5, 5),
        embargo: int = 0,
        vce: VceType = "cluster",
        cluster: Sequence[str] | None = None,
        kernel: Literal["bartlett", "parzen"] = "bartlett",
        bandwidth: int | Literal["auto", "andrews", "nw94"] = "nw94",
        n_reps: int = 1,
        seed: int = 42,
    ) -> None:
        self.data, self.y_col, self.d_col, self.x_cols = data, y, d, list(x)
        self.fe_cols = list(fe) if fe is not None else []
        self.fe_strategy, self.ml_y, self.ml_d = fe_strategy, ml_y, ml_d
        self.resampling, self.n_folds, self.embargo = resampling, n_folds, embargo
        self.vce, self.cluster_cols = vce, list(cluster) if cluster is not None else []
        self.kernel, self.bandwidth, self.n_reps, self.seed = kernel, bandwidth, n_reps, seed

        main_fes = [f for f in self.fe_cols if "#" not in f]
        self.unit_col = unit_id or (main_fes[0] if len(main_fes) >= 1 else None)
        self.time_col = time_id or (main_fes[1] if len(main_fes) >= 2 else None)
        if self.unit_col is None or self.time_col is None:
            raise ValueError("Specify \`unit_id\` and \`time_id\` or pass >= 2 main terms in \`fe\`.")
        self._raw_res = self._boot_res = self._diag_res = None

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
        kind_y, obj_y = self._resolve_learner(self.ml_y, offset=11)
        kind_d, obj_d = self._resolve_learner(self.ml_d, offset=29)
        k_unit, k_time = self.n_folds if isinstance(self.n_folds, tuple) else (int(self.n_folds), int(self.n_folds))
        config = {
            "fe_strategy": self.fe_strategy, "resampling": self.resampling,
            "k_unit": k_unit, "k_time": k_time, "embargo": self.embargo,
            "vce": self.vce, "kernel": self.kernel, "bandwidth": self.bandwidth,
            "n_reps": self.n_reps, "seed": self.seed,
            "learner_y_kind": kind_y, "learner_d_kind": kind_d,
            "enet_y": obj_y.__dict__ if isinstance(obj_y, ElasticNetSpec) else None,
            "enet_d": obj_d.__dict__ if isinstance(obj_d, ElasticNetSpec) else None,
        }
        self._arrays = arrays
        self._source_indices = arrays["valid_indices"]
        self._clusters = arrays["clusters"]
        self._raw_res = _rs.fit_plpr_py(
            y=arrays["y"], d=arrays["d"], x=arrays["x"],
            unit_id=arrays["unit_id"], time_id=arrays["time_id"],
            fe_groups=arrays["fe_groups"], clusters=arrays["clusters"],
            ml_y=None if kind_y != "host" else obj_y,
            ml_d=None if kind_d != "host" else obj_d,
            config=config,
        )
        self._fitted = True
        return self

    def bootstrap(self, n_boot: int = 2000, weights: Literal["mammen", "rademacher"] = "mammen", alpha: float = 0.05) -> "PLPR":
        self._boot_res = _rs.wild_bootstrap_plpr_py(
            plpr_result=self._raw_res, clusters=self._arrays["clusters"],
            n_boot=n_boot, weights=weights, alpha=alpha, seed=self.seed + 101,
        )
        return self

    def sensitivity(self, r2_y: float = 0.05, r2_d: float = 0.05, theta_null: float = 0.0, alpha: float = 0.05) -> dict[str, float]:
        return _rs.ovb_sensitivity_plpr_py(
            plpr_result=self._raw_res, clusters=self._arrays["clusters"],
            r2_y=r2_y, r2_d=r2_d, theta_null=theta_null, alpha=alpha,
        )

    def diagnostics(self) -> dict[str, Any]:
        if self._diag_res is None:
            self._diag_res = _rs.diagnostics_plpr_py(
                plpr_result=self._raw_res, y=self._arrays["y"], d=self._arrays["d"],
                unit_id=self._arrays["unit_id"], time_id=self._arrays["time_id"], seed=self.seed,
            )
        return self._diag_res


class LPDML(PLPR):
    """Dynamic Local Projection DML with simultaneous wild-bootstrap uniform confidence bands."""
    def __init__(self, *args: Any, max_horizon: int = 4, outcome_spec: str = "long_difference", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_horizon, self.outcome_spec = max_horizon, outcome_spec`,
  },
  {
    id: 'r_plpr',
    category: 'wrappers',
    label: 'R Wrapper (S3 + mlr3)',
    path: 'r/R/plpr.R',
    language: 'r',
    summary:
      'Three-part fixest-style formula parser (y ~ d | controls | fe1 + fe2^fe3), 0-based integer factor encoding, mlr3 SuperLearner bridge, and S3 coef/vcov/confint/summary methods.',
    code: `# r/R/plpr.R

#' Partially Linear Panel Regression (PLPR) via Panel-Native Double ML
#' @param formula Three-part formula \`y ~ d | x1 + x2 | fe1 + fe2^fe3\`.
#' @export
plpr <- function(
    formula, data, id = NULL,
    fe_strategy = c("cre", "within", "cre_twoway", "ife", "none"),
    ml_y = "rust_lasso", ml_d = "rust_lasso",
    resampling = c("two_way_kfold", "unit_kfold", "block_time_kfold"),
    n_folds = c(5L, 5L), embargo = 0L,
    vce = c("cluster", "driscoll_kraay", "newey_west"),
    cluster = NULL, n_reps = 1L, seed = 42L
) {
  fe_strategy <- match.arg(fe_strategy)
  resampling  <- match.arg(resampling)
  vce         <- match.arg(vce)

  df     <- as.data.frame(data)
  parsed <- parse_paneldml_formula(formula)

  if (is.null(id)) {
    main_fes <- parsed$fe_terms[!grepl("[:^]", parsed$fe_terms)]
    if (length(main_fes) < 2L)
      stop("Provide \`id = c('unit', 'time')\` or >= 2 main FE terms in \`formula\`.", call. = FALSE)
    id <- main_fes[1:2]
  }
  stopifnot(length(id) == 2L, all(id %in% names(df)))

  x_fml   <- stats::as.formula(paste("~ 0 +", paste(parsed$x_terms, collapse = " + ")))
  mf_vars <- unique(c(parsed$y_var, parsed$d_var, all.vars(x_fml), id, all.vars(parsed$fe_fml), cluster))
  mf_vars <- mf_vars[mf_vars %in% names(df)]

  df_clean <- df[stats::complete.cases(df[, mf_vars, drop = FALSE]), , drop = FALSE]
  y_vec    <- as.double(df_clean[[parsed$y_var]])
  d_vec    <- as.double(df_clean[[parsed$d_var]])
  x_mat    <- stats::model.matrix(x_fml, data = df_clean)
  storage.mode(x_mat) <- "double"

  unit_codes   <- as.integer(factor(df_clean[[id[1L]]])) - 1L
  time_codes   <- as.integer(factor(df_clean[[id[2L]]])) - 1L
  fe_list      <- lapply(parsed$fe_terms, function(term) encode_r_interaction(df_clean, term))
  cl_terms     <- if (is.null(cluster)) id[1L] else cluster
  cluster_list <- lapply(cl_terms, function(term) encode_r_interaction(df_clean, term))

  cb_y <- build_r_learner_callback(ml_y, seed = as.integer(seed) + 11L)
  cb_d <- build_r_learner_callback(ml_d, seed = as.integer(seed) + 29L)
  folds_vec <- as.integer(if (length(n_folds) == 1L) c(n_folds, n_folds) else n_folds[1:2])

  raw <- fit_plpr_r(
    y = y_vec, d = d_vec, x_mat = x_mat,
    unit_id = unit_codes, time_id = time_codes,
    fe_list = fe_list, cluster_list = cluster_list,
    r_callback_y = cb_y, r_callback_d = cb_d,
    config_list = list(
      fe_strategy = fe_strategy, resampling = resampling,
      k_unit = folds_vec[1L], k_time = folds_vec[2L], embargo = as.integer(embargo),
      vce = vce, n_reps = as.integer(n_reps), seed = as.integer(seed),
      ml_y_spec = if (is.character(ml_y)) ml_y else "host_callback",
      ml_d_spec = if (is.character(ml_d)) ml_d else "host_callback"
    )
  )

  structure(
    list(
      theta = raw$theta, se = raw$se, t_stat = raw$t_stat,
      vcov = matrix(raw$se^2, nrow = 1L, ncol = 1L, dimnames = list(parsed$d_var, parsed$d_var)),
      min_clusters = raw$min_clusters, r2_y = raw$r2_y, r2_d = raw$r2_d,
      rmse_y = raw$rmse_y, rmse_d = raw$rmse_d, n_obs = length(y_vec),
      treatment = parsed$d_var, outcome = parsed$y_var,
      fe_strategy = fe_strategy, resampling = resampling, vce = vce,
      n_reps = as.integer(n_reps), raw = raw, call = match.call()
    ),
    class = "paneldml_plpr"
  )
}

build_r_learner_callback <- function(spec, cv_folds = 5L, seed = 42L) {
  if (is.character(spec)) return(NULL)
  learners <- if (inherits(spec, "Learner")) list(spec) else as.list(spec)
  function(x_tr, y_tr, x_te) {
    colnames(x_tr) <- paste0("v", seq_len(ncol(x_tr)))
    colnames(x_te) <- colnames(x_tr)
    df_tr <- data.frame(x_tr, .target = y_tr)
    df_te <- data.frame(x_te)
    task_tr <- mlr3::TaskRegr$new(id = "pdml_fold", backend = df_tr, target = ".target")
    if (length(learners) == 1L) {
      m <- learners[[1L]]$clone(deep = TRUE); m$train(task_tr)
      return(as.double(m$predict_newdata(df_te)$response))
    }
    n <- nrow(df_tr); m_cnt <- length(learners); set.seed(seed)
    fold_ids <- sample(rep(seq_len(cv_folds), length.out = n))
    meta_z <- matrix(0.0, nrow = n, ncol = m_cnt)
    for (v in seq_len(cv_folds)) {
      tr_rows <- which(fold_ids != v); va_rows <- which(fold_ids == v)
      for (j in seq_len(m_cnt)) {
        m <- learners[[j]]$clone(deep = TRUE); m$train(task_tr, row_ids = tr_rows)
        meta_z[va_rows, j] <- as.double(m$predict(task_tr, row_ids = va_rows)$response)
      }
    }
    weights <- solve_superlearner_weights_r(meta_z, y_tr, TRUE)
    pred_out <- numeric(nrow(df_te))
    for (j in seq_len(m_cnt)) if (weights[j] > 0.0) {
      m <- learners[[j]]$clone(deep = TRUE); m$train(task_tr)
      pred_out <- pred_out + weights[j] * as.double(m$predict_newdata(df_te)$response)
    }
    as.double(pred_out)
  }
}

#' @export
coef.paneldml_plpr <- function(object, ...) stats::setNames(object$theta, object$treatment)
#' @export
vcov.paneldml_plpr <- function(object, ...) object$vcov
#' @export
confint.paneldml_plpr <- function(object, parm, level = 0.95, ...) {
  z <- stats::qnorm(1 - (1 - level) / 2)
  matrix(c(object$theta - z * object$se, object$theta + z * object$se), nrow = 1L,
         dimnames = list(object$treatment, sprintf("%.1f %%", 100 * c((1 - level)/2, 1 - (1 - level)/2))))
}`,
  },
  {
    id: 'stata_ado',
    category: 'wrappers',
    label: 'Stata Main (.ado)',
    path: 'stata/paneldml.ado',
    language: 'stata',
    summary:
      'Parenthesized (controls) / (instruments) syntax, # interaction encoding, OS/CPU plugin dispatch, ereturn post for margins/test/esttab, and e(cache_id) handoff.',
    code: `*! version 0.1.0  09dec2026  Panel-Native Double Machine Learning (Rust SPI Core)
program define paneldml, eclass
    version 17.0
    if replay() {
        if "\`e(cmd)'" != "paneldml" error 301
        ereturn display \`0'
        exit
    }

    gettoken subcmd 0 : 0, parse(" ,")
    local subcmd = lower(trim("\`subcmd'"))
    if !inlist("\`subcmd'", "plpr", "plpiv", "irm", "lpdml") {
        di as error "Invalid subcommand '\`subcmd''. Must be one of: plpr, plpiv, irm, lpdml."
        exit 198
    }

    gettoken depvar   0 : 0, parse(" (,")
    gettoken treatvar 0 : 0, parse(" (,")
    gettoken ctrl_block 0 : 0, match(paren)
    if "\`paren'" != "(" {
        di as error "Control variables must be enclosed in parentheses."
        exit 198
    }
    unab controls : \`ctrl_block'

    local instruments ""
    gettoken next_tok rest_check : 0, match(paren2)
    if "\`paren2'" == "(" {
        unab instruments : \`next_tok'
        local 0 \`"\`rest_check'"'
    }

    syntax [if] [in], Absorb(string) [ ID(varlist min=2 max=2) FEStrategy(string) ///
        MLY(string) MLD(string) RESampling(string) Kfolds(numlist integer >=2 min=1 max=2) ///
        EMbargo(integer 0) REPS(integer 1) VCE(string) Boot(integer 0) ///
        Weights(string) Horizon(integer 4) Seed(integer 42) Level(cilevel) ]

    if "\`festrategy'" == "" local festrategy "cre"
    if "\`mly'" == ""        local mly "rust_lasso"
    if "\`mld'" == ""        local mld "rust_lasso"
    if "\`resampling'" == "" local resampling "two_way_kfold"
    if "\`kfolds'" == ""     local kfolds "5 5"
    if "\`weights'" == ""    local weights "mammen"

    marksample touse
    markout \`touse' \`depvar' \`treatvar' \`controls' \`instruments'

    * Encode absorb() and cluster() terms (including industry#year interactions) into 0-based long IDs
    * ... (omitted boilerplate: generates uid_g, tid_g, fe_vars, cl_vars)

    paneldml_ensure_plugin

    local plugin_vars "\`depvar' \`treatvar' \`controls' \`instruments' \`uid_g' \`tid_g' \`fe_vars' \`cl_vars'"
    local meta_counts "\`n_x' \`n_z' \`n_fe' \`n_cl'"
    local algo_flags  "\`festrategy' \`resampling' \`k_unit' \`k_time' \`embargo' \`reps' \`seed' \`horizon'"
    local vce_flags   "\`vcetype' \`boot' \`weights'"
    local out_handles "\`b' \`V' \`s_r2_y' \`s_r2_d' \`s_rmse_y' \`s_rmse_d' \`s_min_cl' \`s_boot_lo' \`s_boot_hi'"

    plugin call paneldml_plugin \`plugin_vars' if \`touse', ///
        "\`subcmd'" "\`meta_counts'" "\`algo_flags'" "\`vce_flags'" "\`mly'" "\`mld'" "\`out_handles'"

    ereturn post \`b' \`V', esample(\`touse') depname(\`depvar') obs(\`n_obs')
    ereturn scalar N_clust  = scalar(\`s_min_cl')
    ereturn scalar r2_y     = scalar(\`s_r2_y')
    ereturn scalar r2_d     = scalar(\`s_r2_d')
    if "\`subcmd'" == "lpdml" ereturn scalar max_horizon = \`horizon'

    ereturn local cmd        "paneldml"
    ereturn local subcmd     "\`subcmd'"
    ereturn local cache_id   "\`_paneldml_cache_id'"
    ereturn local controls   "\`controls'"
    ereturn local festrategy "\`festrategy'"
    ereturn local resampling "\`resampling'"
    ereturn local vcetype    "\`vcetype'"
    ereturn display, level(\`level')
end

program define paneldml_ensure_plugin
    capture program list paneldml_plugin
    if _rc == 0 exit
    local os = lower("\`c(os)'")
    local mach = lower("\`c(machine_type)'")
    local arch "linux64"
    if "\`os'" == "windows" local arch "win64"
    else if "\`os'" == "macosx" local arch = cond(strpos("\`mach'", "arm") > 0 | strpos("\`mach'", "apple") > 0, "mac_arm64", "mac_x86_64")
    program define paneldml_plugin, plugin using("paneldml_\`arch'.plugin")
end`,
  },
  {
    id: 'spi_shim',
    category: 'wrappers',
    label: 'SPI C-Shim & build.rs',
    path: 'crates/paneldml-stata/vendor/spi/spi_shim.c',
    language: 'c',
    summary:
      'Converts StataCorp stplugin.h preprocessor macros (SF_vdata, SF_vstore, SF_mat_store, SF_macro_save) into real linkable C symbols compiled via cc::Build.',
    code: `// crates/paneldml-stata/vendor/spi/spi_shim.c
#include "stplugin.h"

ST_int     spi_in1(void)                                          { return SF_in1(); }
ST_int     spi_in2(void)                                          { return SF_in2(); }
ST_boolean spi_ifobs(ST_int obs)                                  { return SF_ifobs(obs); }
ST_retcode spi_vdata(ST_int var, ST_int obs, ST_double *z)        { return SF_vdata(var, obs, z); }
ST_retcode spi_vstore(ST_int var, ST_int obs, ST_double v)        { return SF_vstore(var, obs, v); }
ST_boolean spi_is_missing(ST_double z)                            { return SF_is_missing(z); }
ST_retcode spi_mat_store(char *mat, ST_int row, ST_int col, ST_double v) {
    return SF_mat_store(mat, row, col, v);
}
ST_retcode spi_scal_save(char *scal, ST_double v)                 { return SF_scal_save(scal, v); }
ST_retcode spi_macro_save(char *mac, char *val)                   { return SF_macro_save(mac, val); }
ST_retcode spi_display(char *s)                                   { return SF_display(s); }
ST_retcode spi_error(char *s)                                     { return SF_error(s); }

// ---------------------------------------------------------------------------
// crates/paneldml-stata/build.rs
// ---------------------------------------------------------------------------
// fn main() {
//     println!("cargo:rerun-if-changed=vendor/spi/stplugin.c");
//     println!("cargo:rerun-if-changed=vendor/spi/stplugin.h");
//     println!("cargo:rerun-if-changed=vendor/spi/spi_shim.c");
//     let mut build = cc::Build::new();
//     build.file("vendor/spi/stplugin.c").file("vendor/spi/spi_shim.c").include("vendor/spi");
//     match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
//         Ok("windows") => { build.define("SYSTEM", "STWIN32"); }
//         Ok("macos")   => { build.define("SYSTEM", "APPLEMAC"); }
//         _             => { build.define("SYSTEM", "OPUNIX"); }
//     }
//     build.compile("stplugin_spi");
// }`,
  },

  // -------------------- STATA POST-ESTIMATION SUITE --------------------
  {
    id: 'stata_cate_ado',
    category: 'postest',
    label: 'paneldml_cate.ado',
    path: 'stata/paneldml_cate.ado',
    language: 'stata',
    summary:
      'rclass post-estimation command preserving e() for Moderator BLP, BLP calibration, GATES with simultaneous wild-bootstrap bands, twoway plotting, and genproxy()/gengroup() CLAN write-back.',
    code: `*! version 0.1.0  09dec2026  CATE_Panel: Moderator BLP & GATES with Simultaneous Wild-Bootstrap Bands
program define paneldml_cate, rclass
    version 17.0
    if "\`e(cmd)'" != "paneldml" {
        di as error "paneldml_cate requires a prior paneldml estimation."
        exit 301
    }
    if !inlist("\`e(subcmd)'", "plpr", "irm", "lpdml") {
        di as error "paneldml_cate is supported after plpr, irm, or lpdml."
        exit 198
    }

    gettoken subcmd 0 : 0, parse(" ,")
    local subcmd = lower(trim("\`subcmd'"))
    if !inlist("\`subcmd'", "blp", "gates") {
        di as error "Use 'paneldml_cate blp' or 'paneldml_cate gates'."
        exit 198
    }
    _paneldml_cate_ensure_plugin
    if "\`subcmd'" == "blp" _paneldml_cate_blp \`0'
    else                    _paneldml_cate_gates \`0'
    return add
end

* Subcommand 1: paneldml_cate blp varlist [, horizon(#) nocenter boot(2000) weights(mammen) level(95) seed(42)]
* Calls: plugin call paneldml_plugin \`varlist', "cate_blp" "\`blp_params'" "\`out_handles'"
* Returns: r(table) [(q+1) x 7], r(V), r(crit_simultaneous), r(p_joint_het), r(N), r(N_clust)

* Subcommand 2: paneldml_cate gates [varlist] [, ngroups(5) mlcate(rust_lasso) ridge(1.0)
*   resampling() kfolds(5 5) boot(2000) weights(mammen) genproxy(newvar) gengroup(newvar) plot saving()]
* Calls: plugin call paneldml_plugin \`varlist' \`out_vars', "cate_gates" "\`gates_params'" "\`learner_flags'" "\`out_handles'"
* Returns: r(gates) [G x 9], r(V), r(beta_ate), r(beta_het), r(p_het), r(tb_diff), r(tb_p), r(p_joint_het)

* Publication-ready GATES plot with simultaneous uniform band + pointwise CI + ATE dashed line:
*   twoway (rcap Sim_Lo Sim_Hi Group, lcolor(navy%45) lwidth(medthick)) ///
*          (rcap Pt_Lo Pt_Hi Group, lcolor(navy) lwidth(medium)) ///
*          (connected Gamma Group, lcolor(navy) mcolor(navy) msymbol(O)), ///
*          yline(\`ate_val', lpattern(dash) lcolor(cranberry)) xlabel(1(1)\`ngroups')`,
  },
  {
    id: 'stata_sens_ado',
    category: 'postest',
    label: 'paneldml_sens.ado',
    path: 'stata/paneldml_sens.ado',
    language: 'stata',
    summary:
      'Chernozhukov et al. (2022) Panel OVB sensitivity bounds, Robustness Values (RV, RV_alpha), observed-covariate benchmark() calibration, and twoway contour plots directly from LAST_FIT.',
    code: `*! version 0.1.0  09dec2026  Chernozhukov et al. (2022) Panel OVB Sensitivity Analysis
program define paneldml_sens, rclass
    version 17.0
    if "\`e(cmd)'" != "paneldml" error 301
    if !inlist("\`e(subcmd)'", "plpr", "lpdml") error 198

    syntax [, R2Y(real 0.05) R2D(real 0.05) NUll(real 0) Level(cilevel) ///
              Horizon(integer 0) BENCHmark(varlist) MULTY(real 1) MULTD(real 1) ///
              CONtour GRid(numlist >=0 <1 ascending min=2 max=25) SAVing(string)]

    local alpha = (100 - \`level') / 100
    * Map optional benchmark(varlist) names to 0-based indices inside e(controls)
    local bench_idx ""
    if "\`benchmark'" != "" {
        local all_ctrls "\`e(controls)'"
        foreach bvar of local benchmark {
            local pos : list posof "\`bvar'" in all_ctrls
            if \`pos' == 0 error 198
            local idx0 = \`pos' - 1
            local bench_idx "\`bench_idx' \`idx0'"
        }
    }

    local sens_params "\`e(cache_id)' \`horizon' \`r2y' \`r2d' \`null' \`alpha' \`multy' \`multd'"
    plugin call paneldml_plugin, "sensitivity" "\`sens_params'" "\`bench_idx'" "\`out_scalars'"

    if "\`contour'" != "" {
        if "\`grid'" == "" local grid "0 0.05 0.10 0.15 0.20 0.25 0.30"
        plugin call paneldml_plugin, "sensitivity_contour" "\`e(cache_id)' \`horizon' \`null' \`alpha'" "\`grid'" "\`C'"
        * Renders twoway contour of Lower/Upper bound moving toward null(theta_0) and returns r(contour)
    }

    * Returns r(theta_short), r(se_short), r(scale), r(max_bias), r(bound_lo), r(bound_hi),
    * r(ci_lo), r(ci_hi), r(rv), r(rv_alpha), r(table), and optional r(contour).
end`,
  },
  {
    id: 'stata_diag_ado',
    category: 'postest',
    label: 'paneldml_diag.ado',
    path: 'stata/paneldml_diag.ado',
    language: 'stata',
    summary:
      'Audits out-of-fold nuisance R²/RMSE, treatment leverage, empirical Neyman-orthogonality balance, within-unit AR(1), and parallel Pesaran (2004/2015) CD with actionable modeling alerts.',
    code: `*! version 0.1.0  09dec2026  Nuisance Orthogonalization, AR(1), and Pesaran CD Diagnostics
program define paneldml_diag, rclass
    version 17.0
    if "\`e(cmd)'" != "paneldml" error 301

    syntax [, Horizon(integer 0) MAXCDunits(integer 1500) MINOverlap(integer 4) ///
              ZTHReshold(real 2.58) Seed(integer 42)]

    local diag_params "\`e(cache_id)' \`horizon' \`maxcdunits' \`minoverlap' \`zthreshold' \`seed'"
    plugin call paneldml_plugin, "diagnostics" "\`diag_params'" "\`out_scalars'"

    * Prints 4-section audit table:
    *   1. Nuisance Fit & Treatment Identification (R2, RMSE, Var(d_tilde)/Var(D), Max Leverage)
    *   2. Empirical Neyman-Orthogonality Balance (Unit-Clustered t-test on Corr(d_tilde, m_hat/l_hat))
    *   3. Within-Unit AR(1) Serial Correlation across consecutive calendar periods
    *   4. Pesaran (2004/2015) Cross-Sectional Dependence via Rayon parallel pairwise correlations
    *
    * Actionable alerts mirrored from diagnostics.rs:
    *   - rem_d_var < 2%  -> check over-saturated FEs
    *   - max_lev  > 10%  -> inspect high-leverage outliers
    *   - |t_orth| > z    -> increase regularization or add SuperLearner stacking
    *   - |t_ar1|  > z    -> use unit/two-way clustering or HAC VCE + unit/block-time folds
    *   - |CD|     > z    -> consider festrategy(ife) or vce(driscoll_kraay)
    * Returns 23 r() scalars (incl. r(n_alerts)) and 8x3 r(diag) matrix.
end`,
  },
  {
    id: 'stata_sthlp_suite',
    category: 'postest',
    label: 'SMCL Help Suite (4 files)',
    path: 'stata/paneldml{_sens,_diag,_cate}.sthlp',
    language: 'smcl',
    summary:
      'Complete Stata SMCL documentation covering syntax, options, worked examples, stored e()/r() results, and econometric references across all 4 commands.',
    code: `{smcl}
{* *! version 0.1.0  09dec2026 — SMCL Help Manifest (4 help files)}
{p2colset 1 18 20 2}
{p2col:{bf:paneldml.sthlp}}Main estimation: plpr, plpiv, irm, lpdml (eclass){p_end}
{p2col:{bf:paneldml_sens.sthlp}}Panel OVB sensitivity, RV/RV_alpha, benchmark(), contour (rclass){p_end}
{p2col:{bf:paneldml_diag.sthlp}}Orthogonality, leverage, AR(1), and Pesaran CD diagnostics (rclass){p_end}
{p2col:{bf:paneldml_cate.sthlp}}Moderator BLP, GATES calibration, simultaneous bands, and CLAN (rclass){p_end}
{p2colreset}

* Pre-release SMCL validation loop (catches unmatched tags or line-width wraps):
foreach f in paneldml paneldml_sens paneldml_diag paneldml_cate {
    translate "stata/\`f'.sthlp" "stata/\`f'_check.txt", translator(smcl2txt) replace
}

* Complete 5-line applied Stata workflow:
paneldml irm y treat (x1 x2 x3 x4), absorb(firm_id year) festrategy(cre) ///
    resampling(two_way_kfold) kfolds(5 4) vce(cluster firm_id year) seed(42)

paneldml_cate blp x1 firm_size, boot(2000) weights(mammen)
paneldml_cate gates, ngroups(5) boot(2000) plot saving(fig_gates.gph) ///
    genproxy(cate_hat) gengroup(cate_q5)
tabstat x1 x2 firm_size if inlist(cate_q5, 1, 5), by(cate_q5) stat(mean sd n)
paneldml_diag
paneldml_sens, r2y(0.05) r2d(0.05)`,
  },

  // -------------------- STATA DISTRIBUTION & PACKAGING --------------------
  {
    id: 'stata_pkg',
    category: 'dist',
    label: 'paneldml.pkg (GitHub / SSC)',
    path: 'stata/paneldml.pkg',
    language: 'text',
    summary:
      'Complete Stata package manifest bundling all 4 .ado commands, 4 .sthlp files, and platform-specific g directives for Windows, Apple Silicon, Intel macOS, and Linux64 Rust SPI plugins.',
    code: `v 3
d 'PANELDML': module for Panel-Native Double/Debiased Machine Learning
d
d paneldml implements Panel-Native Double/Debiased Machine Learning (DML)
d backed by a multi-threaded compiled Rust core (paneldml-core). It supports
d Partially Linear Panel Regression (PLPR), Panel IV (PLPIV), Interactive
d Panel Models (IRM), Dynamic Local Projection DML (LPDML), and CATE_Panel
d (BLP / GATES / CLAN) with fold-isolated HDFE absorption, Correlated Random
d Effects (CRE), Bai (2009) Interactive Fixed Effects (IFE), leakage-free
d two-way panel cross-fitting, multi-way Cameron-Gelbach-Miller clustering,
d Driscoll-Kraay / Panel Newey-West HAC variance estimators, and multi-way
d wild cluster multiplier bootstraps for simultaneous uniform bands.
d
d KW: double machine learning
d KW: panel data
d KW: fixed effects
d KW: interactive fixed effects
d KW: multi-way clustering
d KW: local projections
d KW: wild cluster bootstrap
d KW: heterogeneous treatment effects
d
d Requires: Stata version 17
d Distribution-Date: 20261209
d
d Author: Samuel Asumadu Sarkodie, El99Link Research and Technologies LTD, Kumasi, Ghana
d Support: email asumadusarkodiesamuel@yahoo.com
d URL: https://github.com/azontoghost/paneldml
d
f paneldml.ado
f paneldml.sthlp
f paneldml_sens.ado
f paneldml_sens.sthlp
f paneldml_diag.ado
f paneldml_diag.sthlp
f paneldml_cate.ado
f paneldml_cate.sthlp
g WIN64 paneldml_win64.plugin
g WIN64A paneldml_win64.plugin
g MACARM64 paneldml_mac_arm64.plugin
g OSX.ARM64 paneldml_mac_arm64.plugin
g MACINTEL64 paneldml_mac_x86_64.plugin
g OSX.X8664 paneldml_mac_x86_64.plugin
g LINUX64 paneldml_linux64.plugin`,
  },
  {
    id: 'stata_toc',
    category: 'dist',
    label: 'stata.toc & Install Checks',
    path: 'stata/stata.toc',
    language: 'text',
    summary:
      'Stata net install table of contents, one-line GitHub installation command, SSC flat-manifest guidance, and local pre-release verification script.',
    code: `# stata/stata.toc
v 3
d 'PANELDML': Panel-Native Double/Debiased Machine Learning (Rust Core)
d Samuel Asumadu Sarkodie, El99Link Research and Technologies LTD, Kumasi, Ghana
d https://github.com/azontoghost/paneldml
p paneldml Panel-native Double Machine Learning with HDFE, IFE, multi-way clustering, and wild bootstrap

# ---------------------------------------------------------------------------
# 1. One-Line GitHub Installation in Stata
# ---------------------------------------------------------------------------
net install paneldml, from("https://raw.githubusercontent.com/azontoghost/paneldml/main/stata") replace
help paneldml

# ---------------------------------------------------------------------------
# 2. Flat Package Manifest Notes
# ---------------------------------------------------------------------------
# Flat package archives use standard 'f' lines instead of 'g' platform lines.
# Because paneldml.ado dispatches via architecture-suffixed filenames
# (paneldml_win64.plugin, paneldml_mac_arm64.plugin, paneldml_mac_x86_64.plugin,
# paneldml_linux64.plugin), flat manifests can list all 4 plugins as 'f' lines
# with zero edits to paneldml.ado.

# ---------------------------------------------------------------------------
# 3. Local Pre-Release Verification Script
# ---------------------------------------------------------------------------
net describe paneldml, from("\`c(pwd)'/stata")
net install  paneldml, from("\`c(pwd)'/stata") replace
foreach f in paneldml paneldml_sens paneldml_diag paneldml_cate {
    translate "stata/\`f'.sthlp" "stata/\`f'_check.txt", translator(smcl2txt) replace
}
which paneldml
paneldml_ensure_plugin
ado uninstall paneldml`,
  },
  // -------------------- PYTHON & R CATE WRAPPERS --------------------
  {
    id: 'py_cate',
    category: 'cate',
    label: 'Python CATEPanel',
    path: 'python/paneldml/cate.py',
    language: 'python',
    summary:
      'Attaches to fitted PLPR, IRM, or LPDML models with automatic AIPW vs. Robinson R-learner detection, exact source_indices row alignment, CLAN helpers, and matplotlib simultaneous vs. pointwise plots.',
    code: `# python/paneldml/cate.py
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import numpy.typing as npt

from paneldml import ElasticNetSpec, _HostLearnerAdapter, _extract_column, _rs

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
        """Render Moderator BLP under the Editorial Publication Theme."""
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
        return ax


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
        g_lo, g_hi = groups if groups is not None else (0, len(self.group_gamma) - 1)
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
                f"mean_G{g_lo + 1}": float(v_lo.mean()),
                f"mean_G{g_hi + 1}": float(v_hi.mean()),
                "diff_hi_minus_lo": diff,
                "se": se,
                "z_stat": z,
            })
        return pd.DataFrame(rows)

    def plot(self, ax: Any = None, title: str | None = None, save_path: str | None = None) -> Any:
        """Render Sorted GATES under the Editorial Publication Theme."""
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
        return ax


class CATEPanel:
    """Attaches directly to any fitted PLPR, IRM, or LPDML model for Moderator BLP and GATES."""

    def __init__(self, model: Any, horizon: int | None = None) -> None:
        if not getattr(model, "_fitted", False):
            raise RuntimeError("Upstream paneldml model must be fitted before instantiating CATEPanel.")
        self.model = model
        self.horizon = horizon
        self._signal_kind, self._primary, self._secondary, self._signal_label = self._extract_signal()

    def _extract_signal(self) -> tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64] | None, str]:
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
        names = ["_cons", *list(moderators)]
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
        learner: str | ElasticNetSpec | Any = "rust_lasso",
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
        x_mat = _align_external_matrix(frame, feat_cols, getattr(self.model, "_source_indices", None), len(self._primary))
        if isinstance(learner, str):
            learner_kind, host_adapter = learner, None
        elif isinstance(learner, ElasticNetSpec):
            learner_kind, host_adapter = "rust_elasticnet", None
        else:
            learner_kind, host_adapter = "host", _HostLearnerAdapter(learner)

        raw = _rs.estimate_gates_py(
            self._signal_kind,
            self._primary,
            self._secondary,
            x_mat,
            self.model._unit_id,
            self.model._time_id,
            self.model._clusters,
            int(n_groups),
            int(n_folds),
            resampling,
            learner_kind,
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
            group_assignments=np.asarray(raw.group_assignments),
            _source_data=frame,
            _source_indices=getattr(self.model, "_source_indices", None),
        )`,
  },
  {
    id: 'r_cate',
    category: 'cate',
    label: 'R cate.R (S3 & ggplot2)',
    path: 'r/R/cate.R',
    language: 'r',
    summary:
      'R S3 interface (cate_blp, cate_gates, clan) accepting one-sided formulas (~ firm_size + export_share), mlr3 learners, standard coef/vcov/confint/summary methods, and patchwork-composable ggplot2 plots.',
    code: `# r/R/cate.R

#' Extract aligned moderator or proxy feature matrix from formula or character vector
.extract_cate_matrix <- function(spec, data, source_idx = NULL, expected_n = NULL) {
  if (inherits(spec, "formula")) {
    mm <- stats::model.matrix(spec, data = data)
    if ("(Intercept)" %in% colnames(mm)) {
      mm <- mm[, setdiff(colnames(mm), "(Intercept)"), drop = FALSE]
    }
  } else if (is.character(spec)) {
    mm <- as.matrix(data[, spec, drop = FALSE])
  } else {
    stop("moderators/features must be a one-sided formula (~ x1 + x2) or character vector.", call. = FALSE)
  }
  storage.mode(mm) <- "double"
  if (!is.null(source_idx) && nrow(mm) != expected_n) {
    mm <- mm[source_idx, , drop = FALSE]
  }
  if (nrow(mm) != expected_n) {
    stop(sprintf("Row mismatch: external data has %d rows, model expects %d.", nrow(mm), expected_n), call. = FALSE)
  }
  mm
}

#' Moderator Best Linear Predictor (BLP) of Panel CATE
#' @export
cate_blp <- function(model,
                     moderators,
                     data = model$data,
                     center_moderators = TRUE,
                     n_boot = 2000L,
                     weights = c("mammen", "rademacher"),
                     alpha = 0.05,
                     seed = 42L) {
  weights <- match.arg(weights)
  sig <- .extract_causal_signal(model)
  mod_mat <- .extract_cate_matrix(moderators, data, model$source_indices, length(sig$primary))

  raw <- estimate_moderator_blp_r(
    signal_kind       = sig$kind,
    primary           = sig$primary,
    secondary         = sig$secondary,
    moderators        = mod_mat,
    clusters          = model$clusters,
    center_moderators = isTRUE(center_moderators),
    n_boot            = as.integer(n_boot),
    weights           = weights,
    alpha             = as.numeric(alpha),
    seed              = as.numeric(seed)
  )
  term_names <- c("(Intercept)", colnames(mod_mat))
  names(raw$coef) <- term_names
  names(raw$se) <- term_names
  rownames(raw$vcov) <- colnames(raw$vcov) <- term_names
  raw$terms <- term_names
  raw$signal_label <- sig$label
  structure(raw, class = "paneldml_cate_blp")
}

#' Sorted Group Average Treatment Effects (GATES)
#' @export
cate_gates <- function(model,
                       features = model$x_cols,
                       data = model$data,
                       learner = "rust_lasso",
                       n_groups = 5L,
                       n_folds = 5L,
                       resampling = c("unit_kfold", "block_time_kfold", "two_way_kfold"),
                       n_boot = 2000L,
                       weights = c("mammen", "rademacher"),
                       alpha = 0.05,
                       seed = 42L) {
  resampling <- match.arg(resampling)
  weights <- match.arg(weights)
  sig <- .extract_causal_signal(model)
  x_mat <- .extract_cate_matrix(features, data, model$source_indices, length(sig$primary))

  is_host <- !is.character(learner)
  host_cb <- if (is_host) .wrap_mlr3_cate_callback(learner) else NULL
  l_kind  <- if (is_host) "host" else learner

  raw <- estimate_gates_r(
    signal_kind   = sig$kind,
    primary       = sig$primary,
    secondary     = sig$secondary,
    x_features    = x_mat,
    unit_id       = model$unit_id,
    time_id       = model$time_id,
    clusters      = model$clusters,
    n_groups      = as.integer(n_groups),
    n_folds       = as.integer(n_folds),
    resampling    = resampling,
    learner_kind  = l_kind,
    host_callback = host_cb,
    n_boot        = as.integer(n_boot),
    weights       = weights,
    alpha         = as.numeric(alpha),
    seed          = as.numeric(seed)
  )
  raw$data <- data
  raw$source_indices <- model$source_indices
  structure(raw, class = "paneldml_cate_gates")
}

#' Classification Analysis (CLAN) comparing top and bottom GATES groups
#' @export
clan <- function(gates, variables, data = gates$data, groups = c(1L, length(gates$group_gamma))) {
  stopifnot(inherits(gates, "paneldml_cate_gates"))
  mat <- .extract_cate_matrix(variables, data, gates$source_indices, length(gates$group_assignments))
  g_lo <- gates$group_assignments == (groups[1L] - 1L)
  g_hi <- gates$group_assignments == (groups[2L] - 1L)
  do.call(rbind, lapply(colnames(mat), function(nm) {
    v_lo <- mat[g_lo, nm]; v_hi <- mat[g_hi, nm]
    diff <- mean(v_hi) - mean(v_lo)
    se   <- sqrt(stats::var(v_hi) / length(v_hi) + stats::var(v_lo) / length(v_lo))
    data.frame(variable = nm, mean_low = mean(v_lo), mean_high = mean(v_hi), diff = diff, se = se, z = diff / se)
  }))
}

#' S3 Methods & Composable ggplot2 Visualization (compatible with patchwork)
#' @export
coef.paneldml_cate_blp    <- function(object, ...) object$coef
#' @export
vcov.paneldml_cate_blp    <- function(object, ...) object$vcov
#' @export
confint.paneldml_cate_blp <- function(object, simultaneous = TRUE, ...) {
  lo <- if (simultaneous) object$ci_lower_sim else object$ci_lower_pw
  hi <- if (simultaneous) object$ci_upper_sim else object$ci_upper_pw
  cbind(lower = lo, upper = hi)
}

#' @export
plot.paneldml_cate_gates <- function(x, ...) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("Install ggplot2 to plot GATES.", call. = FALSE)
  df <- data.frame(
    group   = factor(paste0("Quantile\nG", seq_along(x$group_gamma)),
                     levels = paste0("Quantile\nG", seq_along(x$group_gamma))),
    idx     = seq_along(x$group_gamma),
    gamma   = x$group_gamma,
    pw_lo   = x$ci_lower_pw,  pw_hi  = x$ci_upper_pw,
    sim_lo  = x$ci_lower_sim, sim_hi = x$ci_upper_sim
  )
  ggplot2::ggplot(df, ggplot2::aes(x = idx, y = gamma)) +
    ggplot2::geom_ribbon(ggplot2::aes(ymin = sim_lo, ymax = sim_hi, fill = "95% Simultaneous (sup-t)"), alpha = 0.55) +
    ggplot2::geom_ribbon(ggplot2::aes(ymin = pw_lo,  ymax = pw_hi,  fill = "95% Pointwise"),            alpha = 0.22) +
    ggplot2::geom_hline(yintercept = x$blp_ate, linetype = "dashed", color = "#b07d2b", linewidth = 0.75) +
    ggplot2::geom_line(color = "#1d4e89", linewidth = 0.95) +
    ggplot2::geom_point(shape = 21, fill = "#ffffff", color = "#1d4e89", size = 2.8, stroke = 1.2) +
    ggplot2::scale_x_continuous(breaks = df$idx, labels = df$group) +
    ggplot2::scale_fill_manual(values = c("95% Simultaneous (sup-t)" = "#c5d7ea", "95% Pointwise" = "#1d4e89")) +
    ggplot2::labs(
      tag      = "PANELDML  ·  SECTION 05  ·  SORTED GATES PROFILE",
      title    = "Sorted Group Average Treatment Effects (GATES)",
      subtitle = sprintf("Top-minus-bottom G%d - G1 = %+.3f (p = %.4f) · Overall BLP ATE = %+.3f",
                         nrow(df), x$top_minus_bottom, x$top_minus_bottom_p, x$blp_ate),
      caption  = "Source: paneldml CATE engine  |  Two-Way Clustered Wild Multiplier sup-t Bands",
      x = "Predicted CATE Quantile Group", y = "Subgroup Treatment Effect", fill = NULL
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(
      plot.background   = ggplot2::element_rect(fill = "#ffffff", color = NA),
      panel.background  = ggplot2::element_rect(fill = "#ffffff", color = NA),
      panel.grid.major.x = ggplot2::element_blank(),
      panel.grid.minor  = ggplot2::element_blank(),
      panel.grid.major.y = ggplot2::element_line(color = "#e2e8f0", linewidth = 0.45),
      axis.line         = ggplot2::element_line(color = "#94a3b8", linewidth = 0.55),
      plot.tag          = ggplot2::element_text(color = "#9a7332", face = "bold", size = 8.5, hjust = 0),
      plot.tag.position = c(0.01, 0.99),
      plot.title        = ggplot2::element_text(family = "serif", face = "bold", size = 16, color = "#0f172a"),
      plot.subtitle     = ggplot2::element_text(color = "#475569", size = 9.5, margin = ggplot2::margin(b = 10)),
      plot.caption      = ggplot2::element_text(color = "#64748b", size = 7.6),
      legend.position   = "top",
      legend.background = ggplot2::element_rect(fill = "#ffffff", color = "#d6d3cb", linewidth = 0.4)
    )
}`,
  },
  {
    id: 'cate_workflow',
    category: 'cate',
    label: 'Side-by-Side Py & R Workflow',
    path: 'examples/cate_py_r_parity.py',
    language: 'python',
    summary:
      'End-to-end Python and R CATE workflows producing bit-identical BLP coefficients, GATES subgroup means, and Editorial Publication monograph plates under seed = 42.',
    code: `# =========================================================================
# PYTHON WORKFLOW (Polars / Pandas + Publication Multi-Panel)
# =========================================================================
import matplotlib.pyplot as plt
import paneldml as pdml
from paneldml.cate import CATEPanel

model = pdml.PLPR(
    data=df, y="y", d="d", x=["x1", "x2", "x3", "x4"],
    fe=["firm_id", "year"], fe_strategy="within",
    ml_y="rust_lasso", ml_d="rust_lasso",
    resampling="two_way_kfold", n_folds=(5, 4),
    cluster=["firm_id", "year"], seed=42,
).fit()

cate  = CATEPanel(model)
blp   = cate.blp(moderators=["x1", "firm_size"], n_boot=2000, weights="mammen", seed=42)
gates = cate.gates(n_groups=5, learner="rust_lasso", n_boot=2000, weights="mammen", seed=42)
clan_df = gates.clan(variables=["x1", "firm_size", "export_share"])

# Explicit fig.add_axes editorial plate (pure #ffffff canvas)
fig = plt.figure(figsize=(13.2, 5.2), dpi=300, facecolor="#ffffff")
hdr = fig.add_axes([0.05, 0.80, 0.90, 0.16])
hdr.axis("off")
hdr.text(0.0, 0.82, "PANELDML  ·  SECTION 04  ·  HETEROGENEITY MONOGRAPH PLATE",
         fontsize=8.8, fontweight="bold", color="#9a7332")
hdr.text(0.0, 0.40, "Moderator BLP & Sorted GATES with Two-Way Simultaneous Bands",
         fontsize=18, fontweight="bold", color="#0f172a", family="serif")
hdr.plot([0.0, 1.0], [0.22, 0.22], color="#b08d57", lw=0.85, alpha=0.65, clip_on=False)
hdr.text(0.0, 0.00, "Cross-fitted PLPR orthogonal signal · Seed = 42 · Mammen wild cluster bootstrap (B = 2,000)",
         fontsize=9.5, color="#475569")

ax1 = fig.add_axes([0.10, 0.16, 0.37, 0.52], facecolor="#ffffff")
ax2 = fig.add_axes([0.56, 0.16, 0.39, 0.52], facecolor="#ffffff")
ax1.set_title("A. Moderator BLP Coefficients", loc="left", family="serif", fontweight="bold", fontsize=11, color="#0f172a", pad=22)
ax2.set_title("B. Sorted GATES Quantile Profile", loc="left", family="serif", fontweight="bold", fontsize=11, color="#0f172a", pad=22)
blp.plot(ax=ax1)
gates.plot(ax=ax2)
fig.text(0.05, 0.03, "Source: paneldml v0.9 · Pure-Rust faer engine", fontsize=7.6, color="#64748b")
fig.text(0.95, 0.03, "Py/R bit-identical (< 1e-10 rel. tol.)", fontsize=7.6, color="#64748b", ha="right")
fig.savefig("figures/fig_cate_monograph.png", dpi=300, facecolor="#ffffff")

# =========================================================================
# R WORKFLOW (identical seed = 42 -> matches Python to < 1e-10 rel. tol.)
# =========================================================================
# library(paneldml)
# library(patchwork)
#
# model <- plpr(
#   y ~ d | x1 + x2 + x3 + x4 | firm_id + year,
#   data = df, fe_strategy = "within",
#   ml_y = "rust_lasso", ml_d = "rust_lasso",
#   resampling = "two_way_kfold", n_folds = c(5L, 4L),
#   cluster = c("firm_id", "year"), seed = 42L
# )
#
# blp     <- cate_blp(model, ~ x1 + firm_size, n_boot = 2000L, weights = "mammen", seed = 42L)
# gates   <- cate_gates(model, n_groups = 5L, learner = "rust_lasso", n_boot = 2000L, seed = 42L)
# clan_df <- clan(gates, ~ x1 + firm_size + export_share)
#
# p <- plot(blp) + plot(gates)
# ggplot2::ggsave("figures/fig_cate_monograph.png", p, width = 13.2, height = 5.2, dpi = 300, bg = "#ffffff")`,
  },
  {
    id: 'r_lpdml',
    category: 'r_postest',
    label: 'R lpdml.R (Dynamic IRF)',
    path: 'r/R/lpdml.R',
    language: 'r',
    summary:
      'Dynamic Local Projection DML (lpdml) with automatic horizon-safe embargoes, mlr3/SuperLearner callbacks, coef/vcov/confint/summary S3 methods, and patchwork-composable ggplot2 IRF bands.',
    code: `# r/R/lpdml.R

#' Dynamic Local Projection Double Machine Learning (LPDML)
#'
#' Estimates dynamic impulse response functions across horizons \`0..max_horizon\`
#' using panel-native DML with automatic horizon-safe embargoes and simultaneous
#' multi-way wild cluster uniform confidence bands.
#'
#' @param formula Three-part formula \`y ~ d | x1 + x2 | fe1 + fe2^fe3\`.
#' @param data A \`data.frame\`, \`data.table\`, or \`tibble\`.
#' @param id Optional character vector \`c("unit_col", "time_col")\`. Inferred from
#'   the first two main FE terms when \`NULL\`.
#' @param fe_strategy One of \`"cre"\`, \`"within"\`, \`"cre_twoway"\`, \`"ife"\`, or \`"none"\`.
#' @param max_horizon Non-negative integer maximum lead horizon \`H\` (default \`4L\`).
#' @param outcome_spec Horizon outcome transformation: \`"long_difference"\`
#'   (\`Y_{i,t+h} - Y_{i,t-1}\`, default) or \`"level"\` (\`Y_{i,t+h}\`).
#' @param auto_horizon_embargo Logical; automatically widen time-block embargo to
#'   at least \`h + 1\` periods at horizon \`h\` (default \`TRUE\`).
#' @param ml_y \`"rust_lasso"\`, \`"rust_elasticnet"\`, an \`mlr3\` \`LearnerRegr\`, or a
#'   list of \`mlr3\` learners for SuperLearner stacking.
#' @param ml_d Same specification as \`ml_y\` for the treatment nuisance model.
#' @param resampling One of \`"two_way_kfold"\`, \`"unit_kfold"\`, or \`"block_time_kfold"\`.
#' @param n_folds Integer scalar or length-2 integer vector \`c(k_unit, k_time)\`.
#' @param embargo Baseline integer embargo buffer around time blocks (default \`0L\`).
#' @param vce One of \`"cluster"\`, \`"driscoll_kraay"\`, or \`"newey_west"\`.
#' @param cluster Optional character vector of cluster variable names (supports
#'   \`"a:b"\` or \`"a^b"\` interactions).
#' @param n_reps Number of repeated cross-fitting splits (default \`1L\`).
#' @param n_boot Number of multi-way wild cluster bootstrap replications (default \`2000L\`).
#' @param weights Wild bootstrap multiplier distribution: \`"mammen"\` (default) or
#'   \`"rademacher"\`.
#' @param level Nominal confidence level for pointwise and simultaneous bands (default \`0.95\`).
#' @param seed Deterministic \`ChaCha8Rng\` integer seed (default \`42L\`).
#' @return An S3 object of class \`"paneldml_lpdml"\`.
#' @export
lpdml <- function(
    formula,
    data,
    id = NULL,
    fe_strategy = c("cre", "within", "cre_twoway", "ife", "none"),
    max_horizon = 4L,
    outcome_spec = c("long_difference", "level"),
    auto_horizon_embargo = TRUE,
    ml_y = "rust_lasso",
    ml_d = "rust_lasso",
    resampling = c("two_way_kfold", "unit_kfold", "block_time_kfold"),
    n_folds = c(5L, 5L),
    embargo = 0L,
    vce = c("cluster", "driscoll_kraay", "newey_west"),
    cluster = NULL,
    n_reps = 1L,
    n_boot = 2000L,
    weights = c("mammen", "rademacher"),
    level = 0.95,
    seed = 42L
) {
  fe_strategy <- match.arg(fe_strategy)
  outcome_spec <- match.arg(outcome_spec)
  resampling <- match.arg(resampling)
  vce <- match.arg(vce)
  weights <- match.arg(weights)

  max_horizon <- as.integer(max_horizon)
  if (is.na(max_horizon) || max_horizon < 0L) {
    stop("\`max_horizon\` must be a non-negative integer.", call. = FALSE)
  }
  if (level <= 0 || level >= 1) {
    stop("\`level\` must lie strictly between 0 and 1.", call. = FALSE)
  }

  df <- as.data.frame(data)
  parsed <- parse_paneldml_formula(formula)

  if (is.null(id)) {
    main_fes <- parsed$fe_terms[!grepl("[:^]", parsed$fe_terms)]
    if (length(main_fes) < 2L) {
      stop("Provide \`id = c('unit', 'time')\` or specify at least two main FE terms in \`formula\`.", call. = FALSE)
    }
    id <- main_fes[1:2]
  }
  stopifnot(length(id) == 2L, all(id %in% names(df)))

  x_fml <- stats::as.formula(paste("~ 0 +", paste(parsed$x_terms, collapse = " + ")))
  mf_vars <- unique(c(parsed$y_var, parsed$d_var, all.vars(x_fml), id, all.vars(parsed$fe_fml), cluster))
  mf_vars <- mf_vars[mf_vars %in% names(df)]

  complete_mask <- stats::complete.cases(df[, mf_vars, drop = FALSE])
  source_rows <- which(complete_mask)
  df_clean <- df[source_rows, , drop = FALSE]
  if (nrow(df_clean) < 4L) {
    stop("Fewer than 4 complete observations remain after dropping missing values.", call. = FALSE)
  }

  y_vec <- as.double(df_clean[[parsed$y_var]])
  d_vec <- as.double(df_clean[[parsed$d_var]])
  x_mat <- stats::model.matrix(x_fml, data = df_clean)
  storage.mode(x_mat) <- "double"

  unit_codes <- encode_r_factor_zero_based(df_clean[[id[1L]]])
  # Preserve exact integer calendar spacing when time column is integer/numeric.
  time_raw <- df_clean[[id[2L]]]
  time_codes <- if (is.numeric(time_raw) && all(time_raw == floor(time_raw))) {
    as.integer(time_raw - min(time_raw))
  } else {
    encode_r_factor_zero_based(time_raw)
  }

  fe_list <- lapply(parsed$fe_terms, function(term) encode_r_interaction(df_clean, term))
  cl_terms <- if (is.null(cluster)) id[1L] else cluster
  cluster_list <- lapply(cl_terms, function(term) encode_r_interaction(df_clean, term))

  cb_y <- build_r_learner_callback(ml_y, seed = as.integer(seed) + 11L)
  cb_d <- build_r_learner_callback(ml_d, seed = as.integer(seed) + 29L)
  folds_vec <- as.integer(if (length(n_folds) == 1L) c(n_folds, n_folds) else n_folds[1:2])

  config_list <- list(
    fe_strategy = fe_strategy,
    max_horizon = max_horizon,
    outcome_spec = outcome_spec,
    auto_horizon_embargo = isTRUE(auto_horizon_embargo),
    resampling = resampling,
    k_unit = folds_vec[1L],
    k_time = folds_vec[2L],
    embargo = as.integer(embargo),
    vce = vce,
    n_reps = as.integer(n_reps),
    n_boot = as.integer(n_boot),
    weights = weights,
    alpha = as.double(1.0 - level),
    seed = as.integer(seed),
    ml_y_spec = if (is.character(ml_y)) ml_y else "host_callback",
    ml_d_spec = if (is.character(ml_d)) ml_d else "host_callback"
  )

  raw <- fit_lpdml_r(
    y = y_vec,
    d = d_vec,
    x_mat = x_mat,
    unit_id = unit_codes,
    time_id = time_codes,
    fe_list = fe_list,
    cluster_list = cluster_list,
    r_callback_y = cb_y,
    r_callback_d = cb_d,
    config_list = config_list
  )

  # Map 0-based Rust local indices inside each horizon state back to 1-based rows of \`df\`.
  if (!is.null(raw$horizons)) {
    raw$horizons <- lapply(raw$horizons, function(st) {
      if (!is.null(st$active_idx)) {
        st$source_rows <- source_rows[as.integer(st$active_idx) + 1L]
      } else {
        st$source_rows <- source_rows[seq_along(st$y_tilde)]
      }
      st
    })
  }

  h_seq <- seq.int(0L, max_horizon)
  h_labels <- paste0("h=", h_seq)
  theta_vec <- as.double(raw$theta)
  se_vec <- as.double(raw$se)
  t_vec <- ifelse(se_vec > 0, theta_vec / se_vec, NA_real_)

  horizons_df <- data.frame(
    horizon = h_seq,
    n_obs = as.integer(raw$n_obs),
    theta = theta_vec,
    se = se_vec,
    t_stat = t_vec,
    p_value = 2.0 * stats::pnorm(-abs(t_vec)),
    pt_lower = as.double(raw$pt_lower),
    pt_upper = as.double(raw$pt_upper),
    sim_lower = as.double(raw$sim_lower),
    sim_upper = as.double(raw$sim_upper),
    r2_y = as.double(raw$r2_y),
    r2_d = as.double(raw$r2_d),
    stringsAsFactors = FALSE
  )

  vcov_mat <- if (!is.null(raw$vcov)) {
    m <- raw$vcov
    dimnames(m) <- list(h_labels, h_labels)
    m
  } else {
    m <- diag(se_vec^2, nrow = length(se_vec), ncol = length(se_vec))
    dimnames(m) <- list(h_labels, h_labels)
    m
  }

  structure(
    list(
      horizons = horizons_df,
      coef = stats::setNames(theta_vec, h_labels),
      se = stats::setNames(se_vec, h_labels),
      vcov = vcov_mat,
      crit_simultaneous = as.double(raw$crit_simultaneous),
      joint_p_value = as.double(raw$joint_p_value),
      min_clusters = as.integer(raw$min_clusters),
      max_horizon = max_horizon,
      outcome_spec = outcome_spec,
      fe_strategy = fe_strategy,
      resampling = resampling,
      vce = vce,
      n_reps = as.integer(n_reps),
      n_boot = as.integer(n_boot),
      weights = weights,
      level = level,
      treatment = parsed$d_var,
      outcome = parsed$y_var,
      x_terms = parsed$x_terms,
      formula = formula,
      id = id,
      cluster = cluster,
      data = df,
      unit_id = unit_codes,
      time_id = time_codes,
      clusters = cluster_list,
      source_rows = source_rows,
      raw = raw,
      call = match.call()
    ),
    class = "paneldml_lpdml"
  )
}

#' @export
coef.paneldml_lpdml <- function(object, ...) {
  object$coef
}

#' @export
vcov.paneldml_lpdml <- function(object, ...) {
  object$vcov
}

#' @export
confint.paneldml_lpdml <- function(object, parm, type = c("simultaneous", "pointwise"), ...) {
  type <- match.arg(type)
  df <- object$horizons
  mat <- if (type == "simultaneous") {
    cbind(df$sim_lower, df$sim_upper)
  } else {
    cbind(df$pt_lower, df$pt_upper)
  }
  rownames(mat) <- paste0("h=", df$horizon)
  colnames(mat) <- sprintf("%.1f %%", 100 * c((1 - object$level) / 2, 1 - (1 - object$level) / 2))
  if (!missing(parm)) {
    mat <- mat[parm, , drop = FALSE]
  }
  mat
}

#' @export
summary.paneldml_lpdml <- function(object, ...) {
  structure(object, class = "summary.paneldml_lpdml")
}

#' @export
print.summary.paneldml_lpdml <- function(x, digits = 4L, ...) {
  lvl <- round(100 * x$level)
  cat(sprintf(
    "PanelDML Dynamic Local Projections (H = 0..%d | %s | %s)\\n",
    x$max_horizon, toupper(x$fe_strategy), x$outcome_spec
  ))
  cat(sprintf(
    "Resampling: %s | VCE: %s | Min Clusters: %d | Wild Boot: %s (B = %d)\\n",
    x$resampling, x$vce, x$min_clusters, x$weights, x$n_boot
  ))
  cat(sprintf(
    "Simultaneous sup-t crit: %.4f | Joint IRF p-value (H0: all theta_h = 0): %.4f\\n\\n",
    x$crit_simultaneous, x$joint_p_value
  ))

  tbl <- x$horizons[, c("horizon", "n_obs", "theta", "se", "t_stat",
                        "pt_lower", "pt_upper", "sim_lower", "sim_upper")]
  num_cols <- setdiff(names(tbl), c("horizon", "n_obs"))
  tbl[num_cols] <- lapply(tbl[num_cols], round, digits = digits)
  names(tbl)[names(tbl) == "pt_lower"]  <- sprintf("pt_%d_lo", lvl)
  names(tbl)[names(tbl) == "pt_upper"]  <- sprintf("pt_%d_hi", lvl)
  names(tbl)[names(tbl) == "sim_lower"] <- sprintf("sim_%d_lo", lvl)
  names(tbl)[names(tbl) == "sim_upper"] <- sprintf("sim_%d_hi", lvl)
  print(tbl, row.names = FALSE)
  invisible(x)
}

#' @export
print.paneldml_lpdml <- function(x, ...) {
  print(summary(x), ...)
}

#' Plot Dynamic Impulse Response Function with Simultaneous Uniform Bands
#'
#' @param x A \`paneldml_lpdml\` object.
#' @param title Optional character title.
#' @param ylab Optional y-axis label.
#' @return A \`ggplot2\` object composable with \`patchwork\`.
#' @export
plot.paneldml_lpdml <- function(x, title = NULL, ylab = NULL, ...) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("Package 'ggplot2' is required for plotting.", call. = FALSE)
  }

  df <- x$horizons
  lvl <- round(100 * x$level)
  ttl <- if (is.null(title)) {
    sprintf("Dynamic Local Projection IRF (Joint p = %.4f, sup-t c = %.2f)",
            x$joint_p_value, x$crit_simultaneous)
  } else {
    title
  }
  yl <- if (is.null(ylab)) {
    sprintf("Cumulative Response of %s to %s", x$outcome, x$treatment)
  } else {
    ylab
  }

  ggplot2::ggplot(df, ggplot2::aes(x = .data$horizon, y = .data$theta)) +
    ggplot2::geom_hline(yintercept = 0, linetype = "dashed", color = "#666666", linewidth = 0.6) +
    ggplot2::geom_ribbon(
      ggplot2::aes(ymin = .data$sim_lower, ymax = .data$sim_upper, fill = "Simultaneous"),
      alpha = 0.16
    ) +
    ggplot2::geom_ribbon(
      ggplot2::aes(ymin = .data$pt_lower, ymax = .data$pt_upper, fill = "Pointwise"),
      alpha = 0.28
    ) +
    ggplot2::geom_line(color = "#1f4e79", linewidth = 0.95) +
    ggplot2::geom_point(color = "#1f4e79", size = 2.6) +
    ggplot2::scale_x_continuous(breaks = df$horizon) +
    ggplot2::scale_fill_manual(
      name = NULL,
      values = c("Simultaneous" = "#1f4e79", "Pointwise" = "#1f4e79"),
      labels = c(
        "Simultaneous" = sprintf("%d%% Simultaneous Uniform Band", lvl),
        "Pointwise" = sprintf("%d%% Pointwise CI", lvl)
      )
    ) +
    ggplot2::labs(
      title = ttl,
      x = "Horizon (h)",
      y = yl
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(legend.position = "bottom", panel.grid.minor = ggplot2::element_blank())
}`,
  },
  {
    id: 'r_postestimation',
    category: 'r_postest',
    label: 'R postestimation.R (Boot / OVB / Diag)',
    path: 'r/R/postestimation.R',
    language: 'r',
    summary:
      'Multi-way wild_bootstrap(), Chernozhukov et al. (2022) ovb_sensitivity() with covariate benchmarking & 2D contour ggplot2 plot, and panel_diagnostics() (orthogonality, AR(1), Pesaran CD).',
    code: `# r/R/postestimation.R

# ---------------------------------------------------------------------------
# 1. Multi-Way Wild Cluster Multiplier Bootstrap
# ---------------------------------------------------------------------------

#' Multi-Way Wild Cluster Multiplier Bootstrap After paneldml
#'
#' Computes pointwise and simultaneous uniform confidence bands via additive
#' multi-way wild cluster multipliers without refitting machine learning models.
#'
#' @param object A fitted \`paneldml_plpr\`, \`paneldml_lpdml\`, \`paneldml_irm\`, or
#'   \`paneldml_plpiv\` object.
#' @param n_boot Number of bootstrap replications (default \`2000L\`).
#' @param weights Wild multiplier distribution: \`"mammen"\` (default) or \`"rademacher"\`.
#' @param level Nominal confidence level (default \`0.95\`).
#' @param finite_sample_scale Logical; apply \`G_c / (G_c - 1)\` cluster scaling (default \`TRUE\`).
#' @param seed Deterministic \`ChaCha8Rng\` integer seed (default \`42L\`).
#' @return An S3 object of class \`"paneldml_bootstrap"\`.
#' @export
wild_bootstrap <- function(
    object,
    n_boot = 2000L,
    weights = c("mammen", "rademacher"),
    level = 0.95,
    finite_sample_scale = TRUE,
    seed = 42L
) {
  weights <- match.arg(weights)
  n_boot <- as.integer(n_boot)
  if (is.na(n_boot) || n_boot < 10L) {
    stop("\`n_boot\` must be an integer of at least 10.", call. = FALSE)
  }
  if (level <= 0 || level >= 1) {
    stop("\`level\` must lie strictly between 0 and 1.", call. = FALSE)
  }

  alpha <- 1.0 - level

  if (inherits(object, "paneldml_lpdml")) {
    inf_mat <- object$raw$influence
    theta_vec <- as.double(object$horizons$theta)
    se_vec <- as.double(object$horizons$se)
    param_names <- paste0("h=", object$horizons$horizon)
    clusters <- object$clusters
  } else {
    st <- extract_postest_state_r(object, horizon = 0L)
    n <- length(st$scores)
    denom <- -as.double(n) * as.double(st$jacobian)
    inf_mat <- matrix(st$scores / denom, nrow = n, ncol = 1L)
    theta_vec <- as.double(st$theta)
    se_vec <- as.double(st$se)
    param_names <- st$param_name
    clusters <- st$clusters
  }

  storage.mode(inf_mat) <- "double"
  raw <- wild_bootstrap_r(
    influence = inf_mat,
    theta = theta_vec,
    se = se_vec,
    cluster_list = clusters,
    n_boot = n_boot,
    weights = weights,
    alpha = as.double(alpha),
    finite_sample_scale = isTRUE(finite_sample_scale),
    seed = as.integer(seed)
  )

  tbl <- data.frame(
    term = param_names,
    estimate = theta_vec,
    se = se_vec,
    pt_lower = as.double(raw$pt_lower),
    pt_upper = as.double(raw$pt_upper),
    sim_lower = as.double(raw$sim_lower),
    sim_upper = as.double(raw$sim_upper),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      table = tbl,
      theta = stats::setNames(theta_vec, param_names),
      se = stats::setNames(se_vec, param_names),
      pt_lower = as.double(raw$pt_lower),
      pt_upper = as.double(raw$pt_upper),
      sim_lower = as.double(raw$sim_lower),
      sim_upper = as.double(raw$sim_upper),
      crit_pointwise = as.double(raw$crit_pointwise),
      crit_simultaneous = as.double(raw$crit_simultaneous),
      joint_p_value = as.double(raw$joint_p_value),
      n_boot = n_boot,
      weights = weights,
      level = level,
      call = match.call()
    ),
    class = "paneldml_bootstrap"
  )
}

#' @export
confint.paneldml_bootstrap <- function(object, parm, type = c("simultaneous", "pointwise"), ...) {
  type <- match.arg(type)
  tbl <- object$table
  mat <- if (type == "simultaneous") {
    cbind(tbl$sim_lower, tbl$sim_upper)
  } else {
    cbind(tbl$pt_lower, tbl$pt_upper)
  }
  rownames(mat) <- tbl$term
  colnames(mat) <- sprintf("%.1f %%", 100 * c((1 - object$level) / 2, 1 - (1 - object$level) / 2))
  if (!missing(parm)) {
    mat <- mat[parm, , drop = FALSE]
  }
  mat
}

#' @export
summary.paneldml_bootstrap <- function(object, ...) {
  structure(object, class = "summary.paneldml_bootstrap")
}

#' @export
print.summary.paneldml_bootstrap <- function(x, digits = 4L, ...) {
  lvl <- round(100 * x$level)
  cat(sprintf("PanelDML Multi-Way Wild Cluster Bootstrap (%s, B = %d)\\n", x$weights, x$n_boot))
  cat(sprintf("Simultaneous sup-t crit: %.4f | Joint p-value: %.4f\\n\\n",
              x$crit_simultaneous, x$joint_p_value))
  tbl <- x$table
  num_cols <- setdiff(names(tbl), "term")
  tbl[num_cols] <- lapply(tbl[num_cols], round, digits = digits)
  names(tbl)[names(tbl) == "pt_lower"]  <- sprintf("pt_%d_lo", lvl)
  names(tbl)[names(tbl) == "pt_upper"]  <- sprintf("pt_%d_hi", lvl)
  names(tbl)[names(tbl) == "sim_lower"] <- sprintf("sim_%d_lo", lvl)
  names(tbl)[names(tbl) == "sim_upper"] <- sprintf("sim_%d_hi", lvl)
  print(tbl, row.names = FALSE)
  invisible(x)
}

#' @export
print.paneldml_bootstrap <- function(x, ...) {
  print(summary(x), ...)
}

# ---------------------------------------------------------------------------
# 2. Panel Omitted Variable Bias (OVB) Sensitivity Bounds
# ---------------------------------------------------------------------------

#' Panel Omitted Variable Bias (OVB) Sensitivity Analysis
#'
#' Implements Chernozhukov et al. (2022) nonparametric OVB bounds, multi-way
#' clustered bound confidence intervals, Robustness Values (\`RV\`, \`RV_alpha\`),
#' observed-covariate benchmarking, and 2D sensitivity contour surfaces.
#'
#' @param object A fitted \`paneldml_plpr\` or \`paneldml_lpdml\` object.
#' @param r2_y Hypothesized partial R-squared of unobserved confounders with
#'   residual outcome (in \`[0, 1)\`, default \`0.05\`).
#' @param r2_d Hypothesized partial R-squared of unobserved confounders with
#'   residual treatment (in \`[0, 1)\`, default \`0.05\`).
#' @param theta_null Null hypothesis value for Robustness Values (default \`0.0\`).
#' @param level Nominal confidence level for clustered bound intervals (default \`0.95\`).
#' @param horizon Target lead horizon (0-based) when \`object\` is a \`paneldml_lpdml\` fit.
#' @param benchmark Optional character vector of control variable names in \`object\`
#'   used to calibrate confounding strength via restricted residual refitting.
#' @param mult_y Multiplier on benchmark outcome partial R-squared (default \`1.0\`).
#' @param mult_d Multiplier on benchmark treatment partial R-squared (default \`1.0\`).
#' @param contour Logical; precompute 2D contour grid over \`grid x grid\` (default \`FALSE\`).
#' @param grid Numeric vector of ascending values in \`[0, 1)\` for contour plotting.
#' @return An S3 object of class \`"paneldml_sensitivity"\`.
#' @export
ovb_sensitivity <- function(
    object,
    r2_y = 0.05,
    r2_d = 0.05,
    theta_null = 0.0,
    level = 0.95,
    horizon = 0L,
    benchmark = NULL,
    mult_y = 1.0,
    mult_d = 1.0,
    contour = FALSE,
    grid = c(0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
) {
  if (!inherits(object, c("paneldml_plpr", "paneldml_lpdml"))) {
    stop("\`ovb_sensitivity()\` supports \`paneldml_plpr\` and \`paneldml_lpdml\` fits.", call. = FALSE)
  }
  if (r2_y < 0 || r2_y >= 1 || r2_d < 0 || r2_d >= 1) {
    stop("\`r2_y\` and \`r2_d\` must lie in [0, 1).", call. = FALSE)
  }
  if (level <= 0 || level >= 1) {
    stop("\`level\` must lie strictly between 0 and 1.", call. = FALSE)
  }

  alpha <- 1.0 - level
  st <- extract_postest_state_r(object, horizon = as.integer(horizon))

  bench_r2_y <- NA_real_
  bench_r2_d <- NA_real_
  eff_r2_y <- as.double(r2_y)
  eff_r2_d <- as.double(r2_d)

  if (!is.null(benchmark)) {
    if (!inherits(object, "paneldml_plpr")) {
      stop("\`benchmark\` refitting is currently supported for \`paneldml_plpr\` fits.", call. = FALSE)
    }
    if (!all(benchmark %in% object$x_terms)) {
      missing_v <- setdiff(benchmark, object$x_terms)
      stop(sprintf("Benchmark variable(s) not in model controls: %s", paste(missing_v, collapse = ", ")),
           call. = FALSE)
    }
    keep_x <- setdiff(object$x_terms, benchmark)
    if (length(keep_x) == 0L) {
      stop("Cannot drop all controls when benchmarking OVB.", call. = FALSE)
    }

    # Refit restricted PLPR excluding benchmark covariates under identical settings
    parsed <- parse_paneldml_formula(object$formula)
    fe_part <- if (length(parsed$fe_terms) > 0L) paste(" |", paste(parsed$fe_terms, collapse = " + ")) else ""
    rest_fml <- stats::as.formula(sprintf(
      "%s ~ %s | %s%s",
      parsed$y_var, parsed$d_var, paste(keep_x, collapse = " + "), fe_part
    ))
    rest_call <- object$call
    rest_call$formula <- rest_fml
    rest_call$data <- object$data[object$source_rows, , drop = FALSE]
    rest_fit <- eval(rest_call, envir = parent.frame())

    raw <- ovb_sensitivity_benchmark_r(
      y_tilde_full = st$y_tilde,
      d_tilde_full = st$d_tilde,
      y_tilde_rest = as.double(rest_fit$raw$y_tilde),
      d_tilde_rest = as.double(rest_fit$raw$d_tilde),
      cluster_list = st$clusters,
      mult_y = as.double(mult_y),
      mult_d = as.double(mult_d),
      theta_null = as.double(theta_null),
      alpha = as.double(alpha)
    )
    bench_r2_y <- as.double(raw$bench_r2_y)
    bench_r2_d <- as.double(raw$bench_r2_d)
    eff_r2_y <- as.double(raw$calibrated_r2_y)
    eff_r2_d <- as.double(raw$calibrated_r2_d)
  } else {
    raw <- ovb_sensitivity_r(
      y_tilde = st$y_tilde,
      d_tilde = st$d_tilde,
      cluster_list = st$clusters,
      r2_y = eff_r2_y,
      r2_d = eff_r2_d,
      theta_null = as.double(theta_null),
      alpha = as.double(alpha)
    )
  }

  contour_df <- NULL
  if (isTRUE(contour)) {
    contour_df <- compute_ovb_contour_df_r(
      y_tilde = st$y_tilde,
      d_tilde = st$d_tilde,
      clusters = st$clusters,
      grid = grid,
      theta_null = theta_null,
      alpha = alpha
    )
  }

  z_crit <- stats::qnorm(1.0 - alpha / 2.0)
  tbl <- data.frame(
    quantity = c("Short Model", "Lower Bound", "Upper Bound"),
    estimate = c(raw$theta_short, raw$bound_lower, raw$bound_upper),
    se = c(raw$se_short, raw$se_lower, raw$se_upper),
    ci_lower = c(raw$theta_short - z_crit * raw$se_short, raw$ci_lower, NA_real_),
    ci_upper = c(raw$theta_short + z_crit * raw$se_short, NA_real_, raw$ci_upper),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      theta_short = as.double(raw$theta_short),
      se_short = as.double(raw$se_short),
      sensitivity_scale = as.double(raw$sensitivity_scale),
      max_bias = as.double(raw$max_bias),
      bound_lower = as.double(raw$bound_lower),
      bound_upper = as.double(raw$bound_upper),
      se_lower = as.double(raw$se_lower),
      se_upper = as.double(raw$se_upper),
      ci_lower = as.double(raw$ci_lower),
      ci_upper = as.double(raw$ci_upper),
      robustness_value = as.double(raw$robustness_value),
      robustness_value_alpha = as.double(raw$robustness_value_alpha),
      r2_y = eff_r2_y,
      r2_d = eff_r2_d,
      theta_null = as.double(theta_null),
      level = level,
      horizon = as.integer(horizon),
      benchmark = benchmark,
      mult_y = as.double(mult_y),
      mult_d = as.double(mult_d),
      bench_r2_y = bench_r2_y,
      bench_r2_d = bench_r2_d,
      table = tbl,
      contour_df = contour_df,
      .cache = list(y_tilde = st$y_tilde, d_tilde = st$d_tilde, clusters = st$clusters),
      call = match.call()
    ),
    class = "paneldml_sensitivity"
  )
}

#' @export
summary.paneldml_sensitivity <- function(object, ...) {
  structure(object, class = "summary.paneldml_sensitivity")
}

#' @export
print.summary.paneldml_sensitivity <- function(x, digits = 4L, ...) {
  cat("PanelDML Omitted Variable Bias Sensitivity (Chernozhukov et al., 2022)\\n")
  if (!is.null(x$benchmark)) {
    cat(sprintf(
      "Benchmark: %s (mult_y = %.2f, mult_d = %.2f) | Raw partial R2: Y = %.4f, D = %.4f\\n",
      paste(x$benchmark, collapse = ", "), x$mult_y, x$mult_d, x$bench_r2_y, x$bench_r2_d
    ))
  }
  cat(sprintf(
    "Evaluated confounding: R2_Y = %.4f, R2_D = %.4f | Null theta_0 = %.4f\\n\\n",
    x$r2_y, x$r2_d, x$theta_null
  ))

  tbl <- x$table
  num_cols <- setdiff(names(tbl), "quantity")
  tbl[num_cols] <- lapply(tbl[num_cols], round, digits = digits)
  print(tbl, row.names = FALSE)

  cat(sprintf(
    "\\nSensitivity scale (S): %.5f | Max |bias|: %.5f\\n",
    x$sensitivity_scale, x$max_bias
  ))
  cat(sprintf(
    "Robustness Value (RV): %.4f  | Adjusted RV (RV_alpha, %d%%): %.4f\\n",
    x$robustness_value, round(100 * x$level), x$robustness_value_alpha
  ))
  invisible(x)
}

#' @export
print.paneldml_sensitivity <- function(x, ...) {
  print(summary(x), ...)
}

#' Plot 2D Panel OVB Sensitivity Contour Surface
#'
#' Draws contour lines of the identified-set bound moving toward \`theta_null\`
#' across \`(R2_D, R2_Y)\` with the critical zero-effect boundary highlighted.
#'
#' @param x A \`paneldml_sensitivity\` object.
#' @param grid Numeric grid in \`[0, 1)\` used if \`x$contour_df\` was not precomputed.
#' @param which Plot \`"point"\` (bound moving toward null, default) or \`"ci"\`
#'   (clustered confidence limit moving toward null).
#' @param title Optional character title.
#' @return A \`ggplot2\` object.
#' @export
plot.paneldml_sensitivity <- function(
    x,
    grid = seq(0, 0.35, length.out = 25L),
    which = c("point", "ci"),
    title = NULL,
    ...
) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("Package 'ggplot2' is required for plotting.", call. = FALSE)
  }
  which <- match.arg(which)

  cdf <- if (!is.null(x$contour_df)) {
    x$contour_df
  } else {
    compute_ovb_contour_df_r(
      y_tilde = x$.cache$y_tilde,
      d_tilde = x$.cache$d_tilde,
      clusters = x$.cache$clusters,
      grid = grid,
      theta_null = x$theta_null,
      alpha = 1.0 - x$level
    )
  }

  toward_null_pos <- x$theta_short >= x$theta_null
  cdf$z_val <- if (which == "point") {
    if (toward_null_pos) cdf$bound_lower else cdf$bound_upper
  } else {
    if (toward_null_pos) cdf$ci_lower else cdf$ci_upper
  }

  ttl <- if (is.null(title)) {
    sprintf("Panel OVB Sensitivity Contour (RV = %.3f, RV_alpha = %.3f)",
            x$robustness_value, x$robustness_value_alpha)
  } else {
    title
  }

  eval_pt <- data.frame(r2_d = x$r2_d, r2_y = x$r2_y)

  ggplot2::ggplot(cdf, ggplot2::aes(x = .data$r2_d, y = .data$r2_y, z = .data$z_val)) +
    ggplot2::geom_contour_filled(bins = 10L, alpha = 0.78) +
    ggplot2::geom_contour(breaks = x$theta_null, color = "#b22222", linewidth = 1.0, linetype = "dashed") +
    ggplot2::geom_point(
      data = eval_pt,
      mapping = ggplot2::aes(x = .data$r2_d, y = .data$r2_y),
      inherit.aes = FALSE,
      color = "#b22222", shape = 18, size = 3.5
    ) +
    ggplot2::labs(
      title = ttl,
      subtitle = sprintf("Dashed red curve: %s crosses null theta_0 = %.3f",
                         if (which == "point") "identified bound" else "clustered CI",
                         x$theta_null),
      x = expression("Confounding with Treatment (Partial " * R[D]^2 * ")"),
      y = expression("Confounding with Outcome (Partial " * R[Y]^2 * ")"),
      fill = if (which == "point") "Bound" else "Clustered CI"
    ) +
    ggplot2::theme_minimal(base_size = 11)
}

# ---------------------------------------------------------------------------
# 3. Nuisance Orthogonalization, AR(1), and Pesaran CD Diagnostics
# ---------------------------------------------------------------------------

#' Panel Nuisance Orthogonalization and Dependence Diagnostics
#'
#' Audits out-of-fold nuisance R-squared and treatment leverage, empirical
#' Neyman-orthogonality balance, within-unit AR(1) serial correlation, and
#' parallel Pesaran (2004/2015) cross-sectional dependence tests.
#'
#' @param object A fitted \`paneldml_plpr\` or \`paneldml_lpdml\` object.
#' @param horizon Target lead horizon (0-based) when \`object\` is a \`paneldml_lpdml\` fit.
#' @param max_cd_units Maximum units evaluated in pairwise Pesaran CD before
#'   deterministic subsampling (default \`1500L\`).
#' @param min_overlap Minimum overlapping calendar periods per unit pair (default \`4L\`).
#' @param z_threshold Absolute z/t threshold triggering actionable alerts (default \`2.58\`).
#' @param seed Deterministic \`ChaCha8Rng\` seed for Pesaran CD subsampling (default \`42L\`).
#' @return An S3 object of class \`"paneldml_diagnostics"\`.
#' @export
panel_diagnostics <- function(
    object,
    horizon = 0L,
    max_cd_units = 1500L,
    min_overlap = 4L,
    z_threshold = 2.58,
    seed = 42L
) {
  if (!inherits(object, c("paneldml_plpr", "paneldml_lpdml"))) {
    stop("\`panel_diagnostics()\` supports \`paneldml_plpr\` and \`paneldml_lpdml\` fits.", call. = FALSE)
  }

  st <- extract_postest_state_r(object, horizon = as.integer(horizon))

  raw <- panel_diagnostics_r(
    y = st$y_eval,
    d = st$d_eval,
    y_hat = st$y_hat,
    d_hat = st$d_hat,
    theta = as.double(st$theta),
    unit_id = st$unit_id,
    time_id = st$time_id,
    max_cd_units = as.integer(max_cd_units),
    min_overlap = as.integer(min_overlap),
    z_threshold = as.double(z_threshold),
    seed = as.integer(seed)
  )

  recs <- as.character(raw$recommendations)
  summary_df <- data.frame(
    check = c(
      "Orthogonality: Corr(d_tilde, m_hat)",
      "Orthogonality: Corr(d_tilde, l_hat)",
      "Within-unit AR(1): d_tilde",
      "Within-unit AR(1): eps_hat",
      "Pesaran CD: d_tilde",
      "Pesaran CD: eps_hat"
    ),
    metric = c(
      raw$orthogonality$corr_d_tilde_m_hat,
      raw$orthogonality$corr_d_tilde_l_hat,
      raw$ar1_treatment$ar1_coef,
      raw$ar1_outcome_eps$ar1_coef,
      raw$cd_treatment$mean_pair_corr,
      raw$cd_outcome_eps$mean_pair_corr
    ),
    statistic = c(
      raw$orthogonality$t_stat_d_m_hat,
      raw$orthogonality$t_stat_d_l_hat,
      raw$ar1_treatment$t_stat,
      raw$ar1_outcome_eps$t_stat,
      raw$cd_treatment$cd_stat,
      raw$cd_outcome_eps$cd_stat
    ),
    p_value = c(
      2.0 * stats::pnorm(-abs(raw$orthogonality$t_stat_d_m_hat)),
      2.0 * stats::pnorm(-abs(raw$orthogonality$t_stat_d_l_hat)),
      2.0 * stats::pnorm(-abs(raw$ar1_treatment$t_stat)),
      2.0 * stats::pnorm(-abs(raw$ar1_outcome_eps$t_stat)),
      raw$cd_treatment$p_value,
      raw$cd_outcome_eps$p_value
    ),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      fit = raw$fit,
      orthogonality = raw$orthogonality,
      ar1_treatment = raw$ar1_treatment,
      ar1_outcome_eps = raw$ar1_outcome_eps,
      cd_treatment = raw$cd_treatment,
      cd_outcome_eps = raw$cd_outcome_eps,
      recommendations = recs,
      summary_table = summary_df,
      z_threshold = as.double(z_threshold),
      horizon = as.integer(horizon),
      fe_strategy = object$fe_strategy,
      resampling = object$resampling,
      call = match.call()
    ),
    class = "paneldml_diagnostics"
  )
}

#' @export
summary.paneldml_diagnostics <- function(object, ...) {
  structure(object, class = "summary.paneldml_diagnostics")
}

#' @export
print.summary.paneldml_diagnostics <- function(x, digits = 4L, ...) {
  cat(sprintf("PanelDML Orthogonalization & Dependence Diagnostics (%s | %s)\\n",
              toupper(x$fe_strategy), x$resampling))
  cat(sprintf(
    "Nuisance Fit   : R2_Y = %.4f (RMSE = %.4f) | R2_D = %.4f (RMSE = %.4f)\\n",
    x$fit$r2_y, x$fit$rmse_y, x$fit$r2_d, x$fit$rmse_d
  ))
  cat(sprintf(
    "Identification : Remaining Var(d_tilde)/Var(D) = %.2f%% | Max Leverage = %.2f%%\\n\\n",
    100 * x$fit$remaining_d_variance_share, 100 * x$fit$max_treatment_leverage
  ))

  tbl <- x$summary_table
  tbl[, c("metric", "statistic", "p_value")] <- lapply(
    tbl[, c("metric", "statistic", "p_value")], round, digits = digits
  )
  print(tbl, row.names = FALSE)

  cat("\\nDiagnostic Alerts:\\n")
  if (length(x$recommendations) == 0L) {
    cat("  [OK] All nuisance orthogonalization and panel dependence checks passed.\\n")
  } else {
    for (msg in x$recommendations) {
      cat(sprintf("  [!] %s\\n", msg))
    }
  }
  invisible(x)
}

#' @export
print.paneldml_diagnostics <- function(x, ...) {
  print(summary(x), ...)
}

#' Plot Standardized Panel Diagnostic Statistics Against Alert Threshold
#'
#' @param x A \`paneldml_diagnostics\` object.
#' @param title Optional character title.
#' @return A \`ggplot2\` object.
#' @export
plot.paneldml_diagnostics <- function(x, title = NULL, ...) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("Package 'ggplot2' is required for plotting.", call. = FALSE)
  }

  df <- x$summary_table
  df$abs_stat <- abs(df$statistic)
  df$flagged <- ifelse(df$abs_stat > x$z_threshold, "Flagged", "Pass")
  df$check <- factor(df$check, levels = rev(df$check))

  ttl <- if (is.null(title)) {
    sprintf("Panel Dependence & Orthogonality Audit (Threshold |z| = %.2f)", x$z_threshold)
  } else {
    title
  }

  ggplot2::ggplot(df, ggplot2::aes(x = .data$abs_stat, y = .data$check, fill = .data$flagged)) +
    ggplot2::geom_col(width = 0.62) +
    ggplot2::geom_vline(xintercept = x$z_threshold, linetype = "dashed", color = "#b22222", linewidth = 0.75) +
    ggplot2::scale_fill_manual(
      name = NULL,
      values = c("Pass" = "#1f4e79", "Flagged" = "#b22222")
    ) +
    ggplot2::labs(
      title = ttl,
      x = "Absolute Test Statistic (|t| or |Pesaran CD|)",
      y = NULL
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(legend.position = "bottom", panel.grid.minor = ggplot2::element_blank())
}

# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

#' @keywords internal
extract_postest_state_r <- function(object, horizon = 0L) {
  if (inherits(object, "paneldml_lpdml")) {
    idx <- as.integer(horizon) + 1L
    if (idx < 1L || idx > nrow(object$horizons)) {
      stop(sprintf("\`horizon\` must lie in 0..%d.", object$max_horizon), call. = FALSE)
    }
    st <- object$raw$horizons[[idx]]
    return(list(
      theta = object$horizons$theta[idx],
      se = object$horizons$se[idx],
      param_name = paste0("h=", horizon),
      y_eval = as.double(st$y_eval),
      d_eval = as.double(st$d_eval),
      y_hat = as.double(st$y_hat),
      d_hat = as.double(st$d_hat),
      y_tilde = as.double(st$y_tilde),
      d_tilde = as.double(st$d_tilde),
      scores = as.double(st$scores),
      jacobian = as.double(st$jacobian),
      unit_id = as.integer(st$unit_id),
      time_id = as.integer(st$time_id),
      clusters = st$clusters
    ))
  }

  if (inherits(object, c("paneldml_plpr", "paneldml_irm", "paneldml_plpiv"))) {
    y_eval <- as.double(object$data[[object$outcome]][object$source_rows])
    d_eval <- as.double(object$data[[object$treatment]][object$source_rows])
    y_tilde <- if (!is.null(object$raw$y_tilde)) as.double(object$raw$y_tilde) else NULL
    d_tilde <- if (!is.null(object$raw$d_tilde)) as.double(object$raw$d_tilde) else NULL
    y_hat <- if (!is.null(object$raw$y_hat)) as.double(object$raw$y_hat) else if (!is.null(y_tilde)) y_eval - y_tilde else NULL
    d_hat <- if (!is.null(object$raw$d_hat)) as.double(object$raw$d_hat) else if (!is.null(d_tilde)) d_eval - d_tilde else NULL

    return(list(
      theta = object$theta,
      se = object$se,
      param_name = object$treatment,
      y_eval = y_eval,
      d_eval = d_eval,
      y_hat = y_hat,
      d_hat = d_hat,
      y_tilde = y_tilde,
      d_tilde = d_tilde,
      scores = as.double(object$raw$scores),
      jacobian = as.double(object$raw$jacobian),
      unit_id = object$unit_id,
      time_id = object$time_id,
      clusters = object$clusters
    ))
  }

  stop("Unsupported \`paneldml\` model object.", call. = FALSE)
}

#' @keywords internal
compute_ovb_contour_df_r <- function(y_tilde, d_tilde, clusters, grid, theta_null, alpha) {
  grid <- as.double(grid)
  if (any(grid < 0 | grid >= 1)) {
    stop("All \`grid\` values must lie in [0, 1).", call. = FALSE)
  }
  mat <- ovb_sensitivity_contour_r(
    y_tilde = y_tilde,
    d_tilde = d_tilde,
    cluster_list = clusters,
    grid_y = grid,
    grid_d = grid,
    theta_null = as.double(theta_null),
    alpha = as.double(alpha)
  )
  df <- as.data.frame(mat)
  names(df) <- c("r2_y", "r2_d", "max_bias", "bound_lower", "bound_upper", "ci_lower", "ci_upper")
  df
}`,
  },
];

export interface StataPipelineStep {
  id: 'fit' | 'blp' | 'gates' | 'diag' | 'sens';
  cmdLabel: string;
  spiCommand: string;
  returnClass: 'eclass' | 'rclass (preserves e())';
  commandText: string;
  cacheAction: string;
  consoleOutput: string;
}

export const STATA_CHAINED_PIPELINE: StataPipelineStep[] = [
  {
    id: 'fit',
    cmdLabel: '1. paneldml irm',
    spiCommand: 'dispatch("irm")',
    returnClass: 'eclass',
    commandText: `paneldml irm y treat (x1 x2 x3 x4), absorb(firm_id year) festrategy(cre) ///
    resampling(two_way_kfold) kfolds(5 4) vce(cluster firm_id year) seed(42)`,
    cacheAction:
      'Ingests Stata sample in single pass into ColumnArena with exact 1-based stata_obs[], computes out-of-fold AIPW pseudo_outcomes[], stores LAST_FIT under token e(cache_id) = "1".',
    consoleOutput: `Panel-Native Double Machine Learning (IRM)         Number of obs   =      2,000
FE strategy : cre                                  Min clusters    =         20
Resampling  : two_way_kfold                        Nuisance R2 (Y) =     0.6412
VCE type    : cluster                              Nuisance R2 (D) =     0.3824
------------------------------------------------------------------------------
           y | Coefficient  Std. err.      z    P>|z|     [95% conf. interval]
-------------+----------------------------------------------------------------
       treat |   1.98412    .07148     27.76   0.000      1.84402     2.12422
------------------------------------------------------------------------------
e(cache_id) = "1"   e(controls) = "x1 x2 x3 x4"   e(subcmd) = "irm"`,
  },
  {
    id: 'blp',
    cmdLabel: '2. paneldml_cate blp',
    spiCommand: 'dispatch("cate_blp")',
    returnClass: 'rclass (preserves e())',
    commandText: `paneldml_cate blp x1 firm_size, boot(2000) weights(mammen)`,
    cacheAction:
      'Verifies token == 1 in LAST_FIT, reads external moderator firm_size at exact cached stata_obs[], projects DoublyRobust AIPW signal, runs 2,000 Mammen wild cluster draws.',
    consoleOutput: `PanelDML CATE Moderator Best Linear Predictor (BLP)
Causal signal  : Doubly Robust (AIPW)           Observations    :      2,000
Wild bootstrap : mammen (B = 2000)              Min clusters    :         20
Simultaneous c :  2.3914                        Joint het. p-val:     0.0005
--------------------------------------------------------------------------------------
     Moderator    Estimate   Clust SE   t-stat   [95% Pointwise]   [95% Simult.]
--------------------------------------------------------------------------------------
         _cons     1.98412    0.07148   27.758   [ 1.8440, 2.1242] [ 1.8132, 2.1551]
            x1     0.89240    0.06812   13.100   [ 0.7589, 1.0259] [ 0.7295, 1.0553]
     firm_size     0.44180    0.05934    7.445   [ 0.3255, 0.5581] [ 0.2999, 0.5837]
--------------------------------------------------------------------------------------
Note: Moderators centered at sample means; _cons equals the overall ATE. e() preserved.`,
  },
  {
    id: 'gates',
    cmdLabel: '3. paneldml_cate gates',
    spiCommand: 'dispatch("cate_gates")',
    returnClass: 'rclass (preserves e())',
    commandText: `paneldml_cate gates, ngroups(5) boot(2000) plot genproxy(cate_hat) gengroup(cate_q5)`,
    cacheAction:
      'Reuses cached controls X from LAST_FIT, cross-fits out-of-fold CATE proxy S_-k(X), computes BLP calibration + 5 sorted GATES groups, writes cate_hat & cate_q5 back to Stata via SF_vstore.',
    consoleOutput: `PanelDML Sorted Group Average Treatment Effects (GATES)
Groups (G)     : 5                              Observations    :      2,000
Wild bootstrap : mammen (B = 2000)              Min clusters    :         20
Simultaneous c :  2.5482                        Joint het. p-val:     0.0000
----------------------------------------------------------------------------------------
1. BLP Calibration (Chernozhukov et al., 2018)
   ATE (beta_1)  =   1.98412 (SE =  0.07148)  HET (beta_2) =   0.97420 (SE =  0.08120, p = 0.0000)
----------------------------------------------------------------------------------------
2. Sorted Subgroup Effects (GATES)
   Group   N_obs      Proxy      Gamma  Clust SE  [95% Point.]    [95% Simult.]
----------------------------------------------------------------------------------------
      G1     400     0.5812    0.61420   0.09812  [ 0.422, 0.807] [ 0.364, 0.864]
      G2     400     1.3420    1.38110   0.09245  [ 1.200, 1.562] [ 1.146, 1.617]
      G3     400     1.9785    1.96420   0.08914  [ 1.790, 2.139] [ 1.737, 2.191]
      G4     400     2.6114    2.58930   0.09408  [ 2.405, 2.774] [ 2.350, 2.829]
      G5     400     3.4018    3.37180   0.10144  [ 3.173, 3.571] [ 3.113, 3.630]
----------------------------------------------------------------------------------------
3. Top-Minus-Bottom Contrast (G5 - G1)
   Diff =   2.75760   SE =  0.14112   t =  19.541   p = 0.0000   [95% CI:  2.4810,  3.0342]
SF_vstore write-back complete: cate_hat (double), cate_q5 (long) ready for CLAN tabstat.`,
  },
  {
    id: 'diag',
    cmdLabel: '4. paneldml_diag',
    spiCommand: 'dispatch("diagnostics")',
    returnClass: 'rclass (preserves e())',
    commandText: `paneldml_diag, zthreshold(2.58)`,
    cacheAction:
      'Audits LAST_FIT out-of-fold residuals directly in Rust (zero Stata dataset scan) for leverage, orthogonality balance, consecutive-calendar AR(1), and Rayon-parallel Pesaran CD.',
    consoleOutput: `PanelDML Nuisance Orthogonalization & Dependence Diagnostics
Estimator : IRM   FE Strategy : cre   Resampling : two_way_kfold
----------------------------------------------------------------------------
1. Nuisance Fit & Treatment Identification
   Outcome  E[Y|X] : R2 =  0.6412   RMSE =   1.04218
   Treat.   E[D|X] : R2 =  0.3824   RMSE =   0.39140
   Remaining Var(d_tilde)/Var(D) :  61.76%    Max obs leverage :   0.48%
2. Empirical Neyman-Orthogonality Balance (Unit-Clustered t-test)
   Corr(d_tilde, m_hat) =   0.0042     t =   0.184     p = 0.8540
   Corr(d_tilde, l_hat) =  -0.0091     t =  -0.392     p = 0.6951
3. Within-Unit AR(1) Serial Correlation (Pairs = 1,800)
   eps_hat (structural) : rho_1 =  0.0214     t =   0.812     p = 0.4168
4. Pesaran (2004/2015) Cross-Sectional Dependence (Pairs = 19,900)
   eps_hat (structural) : rho_bar = 0.0038    CD =  0.531     p = 0.5954
   [OK] All nuisance orthogonalization and panel dependence checks passed.`,
  },
  {
    id: 'sens',
    cmdLabel: '5. paneldml_sens',
    spiCommand: 'dispatch("sensitivity")',
    returnClass: 'rclass (preserves e())',
    commandText: `paneldml_sens, r2y(0.05) r2d(0.05) null(0)`,
    cacheAction:
      'Computes Chernozhukov et al. (2022) OVB identified-set bounds, multi-way clustered influence-function SEs, and RV / RV_alpha directly on cached orthogonal residuals.',
    consoleOutput: `PanelDML Omitted Variable Bias Sensitivity (Chernozhukov et al., 2022)
Confounding    : R2_Y = 0.0500   R2_D = 0.0500   Null theta_0 =  0.0000
--------------------------------------------------------------------------
        Quantity       Estimate     Cluster SE       [95% Conf. Interval]
--------------------------------------------------------------------------
     Short Model       1.984120       0.071480       [  1.84402,   2.12422]
     Lower Bound       1.869240       0.074810       [  1.72261,         .]
     Upper Bound       2.099000       0.075120       [        .,   2.24624]
--------------------------------------------------------------------------
Sensitivity scale (S)  :   2.297600      Max |bias|             :   0.114880
Robustness Value (RV)  :     0.5842      Adjusted RV (RV_alpha) :     0.5519
--------------------------------------------------------------------------`,
  },
];
