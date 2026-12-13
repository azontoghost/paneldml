# benchmarks/src/01_generate_mc_panels.py
from pathlib import Path
import argparse
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

THETA_TRUE = 1.5
LPDML_IRF = np.array([1.5, 1.1, 0.6, 0.2, 0.0])

def make_dgp(dgp_id: str, rep: int) -> pa.Table:
    rng = np.random.default_rng(seed=10_000 * int(dgp_id[-1]) + rep)

    if dgp_id == "dgp1":
        N, T, p = 200, 10, 20
        alpha, gamma = rng.normal(0.0, 1.0, N), rng.normal(0.0, 0.8, T)
        u_id = np.repeat(np.arange(N, dtype=np.uint32), T)
        t_id = np.tile(np.arange(T, dtype=np.uint32), N)
        X = rng.normal(0.0, 1.0, (N * T, p))
        X[:, 0] += 0.5 * alpha[u_id] + 0.4 * gamma[t_id]
        D = 0.8*X[:,0] - 0.5*X[:,1] + 0.4*X[:,3] + alpha[u_id] + gamma[t_id] + rng.normal(0, 1, N*T)
        Y = THETA_TRUE*D + 1.2*X[:,0] - 0.9*X[:,1] + 0.6*X[:,2] + 1.3*alpha[u_id] - gamma[t_id] + rng.normal(0, 1, N*T)

    elif dgp_id == "dgp2":
        # Nonlinear confounding + Correlated Random Effects (Mundlak structure)
        N, T, p = 200, 12, 30
        u_id = np.repeat(np.arange(N, dtype=np.uint32), T)
        t_id = np.tile(np.arange(T, dtype=np.uint32), N)
        mu_u = rng.normal(0.0, 1.0, (N, 4))
        X = rng.normal(0.0, 1.0, (N * T, p))
        X[:, :4] += mu_u[u_id]
        alpha = 1.2 * mu_u[:, 0] - 0.8 * mu_u[:, 1] + rng.normal(0.0, 0.5, N)
        gamma = rng.normal(0.0, 0.6, T)
        nonlin_y = np.sin(np.pi * X[:, 0] * X[:, 1]) + 0.8 * (X[:, 2] ** 2) + (X[:, 3] > 0.0)
        nonlin_d = 0.7 * np.cos(X[:, 0]) + 0.6 * (X[:, 2] ** 2) - 0.5 * (X[:, 3] > 0.0)
        D = nonlin_d + alpha[u_id] + gamma[t_id] + rng.normal(0.0, 0.9, N * T)
        Y = THETA_TRUE * D + nonlin_y + 1.4 * alpha[u_id] + gamma[t_id] + rng.normal(0.0, 1.0, N * T)

    elif dgp_id == "dgp3":
        # Strong within-unit AR(1) persistence (rho = 0.75) + common time shocks
        N, T, p = 150, 20, 20
        u_id = np.repeat(np.arange(N, dtype=np.uint32), T)
        t_id = np.tile(np.arange(T, dtype=np.uint32), N)
        X = rng.normal(0.0, 1.0, (N * T, p))
        alpha, eta_d, eta_y = rng.normal(0, 1, N), rng.normal(0, 0.8, T), rng.normal(0, 1, T)
        v, eps = np.zeros((N, T)), np.zeros((N, T))
        for t in range(T):
            v[:, t]   = (0.75 * v[:, t-1] if t > 0 else 0) + rng.normal(0, 0.7, N) + 0.6 * eta_d[t]
            eps[:, t] = (0.75 * eps[:, t-1] if t > 0 else 0) + rng.normal(0, 0.7, N) + 0.8 * eta_y[t]
        D = 0.7 * X[:, 0] - 0.5 * X[:, 1] + alpha[u_id] + v.ravel()
        Y = THETA_TRUE * D + 1.1 * X[:, 0] + 0.6 * (X[:, 1] ** 2) + 1.2 * alpha[u_id] + eps.ravel()

    elif dgp_id == "dgp4":
        # Rank-2 Interactive Fixed Effects confounding both D and Y
        N, T, p = 100, 25, 15
        u_id = np.repeat(np.arange(N, dtype=np.uint32), T)
        t_id = np.tile(np.arange(T, dtype=np.uint32), N)
        X = rng.normal(0.0, 1.0, (N * T, p))
        shock = (rng.normal(0, 1.2, (N, 2)) @ rng.normal(0, 1.2, (T, 2)).T).ravel()
        D = 0.6 * X[:, 0] + 1.1 * shock + rng.normal(0.0, 0.9, N * T)
        Y = THETA_TRUE * D + 0.9 * X[:, 0] - 0.6 * X[:, 1] + 1.4 * shock + rng.normal(0.0, 0.8, N * T)

    else: # dgp5: Dynamic Local Projections IRF over horizons h = 0..4
        N, T, p = 150, 24, 15
        u_id = np.repeat(np.arange(N, dtype=np.uint32), T)
        t_id = np.tile(np.arange(T, dtype=np.uint32), N)
        X = rng.normal(0.0, 1.0, (N * T, p))
        alpha, gamma = rng.normal(0, 1, N), rng.normal(0, 0.8, T)
        v = rng.normal(0.0, 1.0, (N, T))
        D = 0.7 * X[:, 0] - 0.4 * X[:, 1] + alpha[u_id] + gamma[t_id] + v.ravel()
        y_mat, err_t = np.zeros((N, T)), rng.normal(0.0, 0.5, T)
        for t in range(T):
            dyn = sum(LPDML_IRF[h] * v[:, t - h] for h in range(len(LPDML_IRF)) if t >= h)
            y_mat[:, t] = 1.2 * alpha + gamma[t] + dyn + err_t[t] + rng.normal(0.0, 0.7, N)
        Y = y_mat.ravel() + 0.9 * X[:, 0] + 0.5 * (X[:, 1] ** 2)

    cols = {"unit_id": u_id, "time_id": t_id, "y": Y.astype(np.float64), "d": D.astype(np.float64)}
    for j in range(X.shape[1]):
        cols[f"x{j}"] = X[:, j].astype(np.float64)
    return pa.table(cols)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--dgps", nargs="+", default=["dgp1", "dgp2", "dgp3", "dgp4", "dgp5"])
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--with-dta", action="store_true")
    args = ap.parse_args()
    for dgp in args.dgps:
        (args.out / dgp).mkdir(parents=True, exist_ok=True)
        for rep in range(1, args.reps + 1):
            tbl = make_dgp(dgp, rep)
            pq.write_table(tbl, args.out / dgp / f"rep_{rep:04d}.parquet", compression="zstd")
            if args.with_dta:
                tbl.to_pandas().to_stata(args.out / dgp / f"rep_{rep:04d}.dta", write_index=False, version=118)
