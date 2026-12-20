#!/usr/bin/env Rscript
# scripts/run_r_equiv.R
args <- commandArgs(trailingOnly = TRUE)
csv_path  <- args[1]
json_path <- args[2]

suppressPackageStartupMessages({
  library(paneldml)
  library(jsonlite)
})

df <- utils::read.csv(csv_path)

model <- plpr(
  formula     = y ~ d | x1 + x2 + x3 + x4 | unit_id + time_id,
  data        = df,
  fe_strategy = "within",
  ml_y        = "rust_lasso",
  ml_d        = "rust_lasso",
  resampling  = "two_way_kfold",
  n_folds     = c(5L, 4L),
  cluster     = c("unit_id", "time_id"),
  seed        = 42L
)

boot  <- wild_bootstrap(model, n_boot = 2000L, weights = "mammen", seed = 42L)
blp   <- cate_blp(model, ~ x1 + firm_size, n_boot = 2000L, weights = "mammen", seed = 42L)
gates <- cate_gates(model, n_groups = 5L, learner = "rust_lasso", n_boot = 2000L, weights = "mammen", seed = 42L)

out <- list(
  theta_hat        = unname(coef(model)[1]),
  se_cluster       = unname(sqrt(diag(vcov(model)))[1]),
  boot_crit_sim    = boot$crit_simultaneous[1],
  boot_ci          = c(boot$sim_lower[1], boot$sim_upper[1]),
  blp_coef         = unname(as.numeric(blp$coef)),
  blp_se           = unname(as.numeric(blp$se)),
  blp_joint_het_p  = blp$joint_het_p,
  gates_blp_het    = gates$blp_het,
  gates_gamma      = unname(as.numeric(gates$group_gamma)),
  gates_sim_low    = unname(as.numeric(gates$ci_lower_sim)),
  top_minus_bottom = c(gates$top_minus_bottom, gates$top_minus_bottom_se, gates$top_minus_bottom_p)
)

jsonlite::write_json(out, json_path, auto_unbox = TRUE, digits = 16)
