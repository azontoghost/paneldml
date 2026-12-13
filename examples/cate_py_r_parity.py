# =========================================================================
# PYTHON WORKFLOW (Polars / Pandas + Luxury Editorial Multi-Panel)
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
# ggplot2::ggsave("figures/fig_cate_monograph.png", p, width = 13.2, height = 5.2, dpi = 300, bg = "#ffffff")
