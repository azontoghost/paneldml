# benchmarks/src/02a_run_python.py
import time, tracemalloc
from pathlib import Path
import pyarrow.parquet as pq
from lightgbm import LGBMRegressor
from sklearn.linear_model import LassoCV
import doubleml as dml
import paneldml as pdml

THETA_TRUE = 1.5
Z_95 = 1.959963984540054

def run_timed(fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn()
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return out, elapsed, peak_bytes / (1024.0 ** 2)

def evaluate_rep(dgp: str, rep: int, parquet_path: Path, n_threads: int) -> list[dict]:
    df = pq.read_table(parquet_path).to_pandas()
    x_cols = [c for c in df.columns if c.startswith("x")]
    records = []

    fe_strat = "ife" if dgp == "dgp4" else ("cre" if dgp == "dgp2" else "within")
    resamp = "two_way_kfold" if dgp in {"dgp3", "dgp4"} else "unit_kfold"
    learners = (
        [LGBMRegressor(n_estimators=150, num_leaves=31, n_jobs=n_threads, random_state=rep, verbose=-1),
         LassoCV(cv=5, n_jobs=n_threads)]
        if dgp in {"dgp2", "dgp3"} else "rust_lasso"
    )

    if dgp == "dgp5":
        res, sec, mb = run_timed(lambda: pdml.LPDML(
            data=df, y="y", d="d", x=x_cols, fe=["unit_id", "time_id"], fe_strategy="cre",
            ml_y="rust_lasso", ml_d="rust_lasso", max_horizon=4, outcome_spec="long_difference",
            resampling="two_way_kfold", n_folds=(5, 4), vce="cluster", cluster=["unit_id", "time_id"],
            n_boot=2000, weights="mammen", seed=rep,
        ).fit())
        for h, hz in enumerate(res.horizons):
            records.append(dict(
                dgp=dgp, rep=rep, engine="py", method="paneldml_lpdml_sim", horizon=h,
                theta_true=[1.5, 1.1, 0.6, 0.2, 0.0][h], theta_hat=hz.theta, se=hz.se,
                ci_lo=hz.sim_lower, ci_hi=hz.sim_upper, wall_sec=sec, peak_mb=mb,
            ))
    else:
        res, sec, mb = run_timed(lambda: pdml.PLPR(
            data=df, y="y", d="d", x=x_cols, fe=["unit_id", "time_id"], fe_strategy=fe_strat,
            ml_y=learners, ml_d=learners, resampling=resamp,
            n_folds=(5, 4) if resamp == "two_way_kfold" else 5,
            vce="cluster", cluster=["unit_id", "time_id"], n_reps=1, seed=rep,
        ).fit())
        records.append(dict(
            dgp=dgp, rep=rep, engine="py", method=f"paneldml_{fe_strat}", horizon=0,
            theta_true=THETA_TRUE, theta_hat=res.theta, se=res.se,
            ci_lo=res.theta - Z_95 * res.se, ci_hi=res.theta + Z_95 * res.se,
            wall_sec=sec, peak_mb=mb,
        ))
        # DoubleML IID baseline
        base = (LGBMRegressor(n_estimators=150, num_leaves=31, n_jobs=n_threads, random_state=rep, verbose=-1)
                if dgp == "dgp2" else LassoCV(cv=5, n_jobs=n_threads))
        (theta, se), sec, mb = run_timed(lambda: (
            lambda m: (m.fit(), (float(m.coef[0]), float(m.se[0])))[1]
        )(dml.DoubleMLPLR(dml.DoubleMLData(df, y_col="y", d_cols="d", x_cols=x_cols), ml_l=base, ml_m=base, n_folds=5)))
        records.append(dict(
            dgp=dgp, rep=rep, engine="py", method="doubleml_iid", horizon=0,
            theta_true=THETA_TRUE, theta_hat=theta, se=se,
            ci_lo=theta - Z_95 * se, ci_hi=theta + Z_95 * se, wall_sec=sec, peak_mb=mb,
        ))
    return records
