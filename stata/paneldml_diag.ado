*! version 0.1.0  09dec2026  Nuisance Orthogonalization, AR(1), and Pesaran CD Diagnostics
program define paneldml_diag, rclass
    version 17.0
    if "`e(cmd)'" != "paneldml" error 301

    syntax [, Horizon(integer 0) MAXCDunits(integer 1500) MINOverlap(integer 4) ///
              ZTHReshold(real 2.58) Seed(integer 42)]

    local diag_params "`e(cache_id)' `horizon' `maxcdunits' `minoverlap' `zthreshold' `seed'"
    plugin call paneldml_plugin, "diagnostics" "`diag_params'" "`out_scalars'"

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
end
