# benchmarks/src/02b_run_r.R
suppressPackageStartupMessages({
  library(arrow); library(fixest); library(DoubleML); library(mlr3); library(paneldml)
})

Z_95 <- qnorm(0.975); THETA_TRUE <- 1.5

run_r_dgp <- function(dgp, reps, data_dir = "data", out_dir = "results") {
  rows <- vector("list", reps * 3L); idx <- 1L
  for (r in seq_len(reps)) {
    df <- as.data.frame(read_parquet(sprintf("%s/%s/rep_%04d.parquet", data_dir, dgp, r)))
    x_cols <- grep("^x", names(df), value = TRUE)
    x_rhs  <- paste(x_cols, collapse = " + ")

    # 1. fixest TWFE (linear benchmark with two-way clustered SEs)
    t0 <- proc.time()[["elapsed"]]
    fit_fe <- feols(as.formula(sprintf("y ~ d + %s | unit_id + time_id", x_rhs)),
                    data = df, cluster = ~unit_id + time_id)
    sec_fe <- proc.time()[["elapsed"]] - t0
    b_fe <- unname(coef(fit_fe)[["d"]]); se_fe <- unname(se(fit_fe)[["d"]])
    rows[[idx]] <- data.frame(
      dgp = dgp, rep = r, engine = "r", method = "fixest_twfe", horizon = 0L,
      theta_true = THETA_TRUE, theta_hat = b_fe, se = se_fe,
      ci_lo = b_fe - Z_95 * se_fe, ci_hi = b_fe + Z_95 * se_fe, wall_sec = sec_fe, peak_mb = NA_real_
    ); idx <- idx + 1L

    # 2. paneldml R binding (native Rust core via extendr)
    fe_strat <- if (dgp == "dgp4") "ife" else if (dgp == "dgp2") "cre" else "within"
    t0 <- proc.time()[["elapsed"]]
    fit_p <- plpr(
      formula = as.formula(sprintf("y ~ d | %s | unit_id + time_id", x_rhs)),
      data = df, fe_strategy = fe_strat, ml_y = "rust_lasso", ml_d = "rust_lasso",
      resampling = if (dgp %in% c("dgp3", "dgp4")) "two_way_kfold" else "unit_kfold",
      n_folds = if (dgp %in% c("dgp3", "dgp4")) c(5L, 4L) else 5L,
      vce = "cluster", cluster = c("unit_id", "time_id"), n_reps = 1L, seed = r
    )
    sec_p <- proc.time()[["elapsed"]] - t0
    rows[[idx]] <- data.frame(
      dgp = dgp, rep = r, engine = "r", method = paste0("paneldml_", fe_strat), horizon = 0L,
      theta_true = THETA_TRUE, theta_hat = fit_p$theta, se = fit_p$se,
      ci_lo = fit_p$theta - Z_95 * fit_p$se, ci_hi = fit_p$theta + Z_95 * fit_p$se,
      wall_sec = sec_p, peak_mb = NA_real_
    ); idx <- idx + 1L
  }
  write_parquet(do.call(rbind, rows[seq_len(idx - 1L)]), sprintf("%s/r_%s.parquet", out_dir, dgp))
}
