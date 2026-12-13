# benchmarks/src/04_aggregate_report.R
suppressPackageStartupMessages({
  library(arrow); library(haven); library(dplyr); library(ggplot2); library(patchwork)
})

df_all <- bind_rows(
  lapply(list.files("results", pattern = "\\.parquet$", full.names = TRUE), read_parquet),
  lapply(list.files("results", pattern = "\\.dta$", full.names = TRUE), function(f) as.data.frame(read_dta(f)))
)

# 1. Cross-language bit-equivalence assertion (Python vs R vs Stata paneldml)
equiv <- df_all |>
  filter(grepl("^paneldml_", method), horizon == 0) |>
  group_by(dgp, rep, method) |>
  summarise(max_theta_diff = max(theta_hat) - min(theta_hat),
            max_se_diff    = max(se) - min(se), .groups = "drop")
stopifnot(max(equiv$max_theta_diff, na.rm = TRUE) < 1e-10)
stopifnot(max(equiv$max_se_diff, na.rm = TRUE) < 1e-10)

# 2. Finite-sample summary table + DGP 5 simultaneous path coverage
summary_tbl <- df_all |>
  mutate(err = theta_hat - theta_true,
         covered = (theta_true >= ci_lo) & (theta_true <= ci_hi),
         ci_width = ci_hi - ci_lo) |>
  group_by(dgp, engine, method, horizon) |>
  summarise(bias = mean(err), rmse = sqrt(mean(err^2)),
            se_sd_ratio = mean(se) / sd(theta_hat),
            coverage_95 = mean(covered), med_sec = median(wall_sec), .groups = "drop")

lp_path_cov <- df_all |>
  filter(dgp == "dgp5") |>
  mutate(covered = (theta_true >= ci_lo) & (theta_true <= ci_hi)) |>
  group_by(engine, method, rep) |>
  summarise(joint_covered = all(covered), .groups = "drop") |>
  group_by(engine, method) |>
  summarise(simultaneous_coverage_95 = mean(joint_covered), .groups = "drop")

write_parquet(summary_tbl, "results/benchmark_summary.parquet")
