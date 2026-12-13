*! version 0.1.0  09dec2026  Chernozhukov et al. (2022) Panel OVB Sensitivity Analysis
program define paneldml_sens, rclass
    version 17.0
    if "`e(cmd)'" != "paneldml" error 301
    if !inlist("`e(subcmd)'", "plpr", "lpdml") error 198

    syntax [, R2Y(real 0.05) R2D(real 0.05) NUll(real 0) Level(cilevel) ///
              Horizon(integer 0) BENCHmark(varlist) MULTY(real 1) MULTD(real 1) ///
              CONtour GRid(numlist >=0 <1 ascending min=2 max=25) SAVing(string)]

    local alpha = (100 - `level') / 100
    * Map optional benchmark(varlist) names to 0-based indices inside e(controls)
    local bench_idx ""
    if "`benchmark'" != "" {
        local all_ctrls "`e(controls)'"
        foreach bvar of local benchmark {
            local pos : list posof "`bvar'" in all_ctrls
            if `pos' == 0 error 198
            local idx0 = `pos' - 1
            local bench_idx "`bench_idx' `idx0'"
        }
    }

    local sens_params "`e(cache_id)' `horizon' `r2y' `r2d' `null' `alpha' `multy' `multd'"
    plugin call paneldml_plugin, "sensitivity" "`sens_params'" "`bench_idx'" "`out_scalars'"

    if "`contour'" != "" {
        if "`grid'" == "" local grid "0 0.05 0.10 0.15 0.20 0.25 0.30"
        plugin call paneldml_plugin, "sensitivity_contour" "`e(cache_id)' `horizon' `null' `alpha'" "`grid'" "`C'"
        * Renders twoway contour of Lower/Upper bound moving toward null(theta_0) and returns r(contour)
    }

    * Returns r(theta_short), r(se_short), r(scale), r(max_bias), r(bound_lo), r(bound_hi),
    * r(ci_lo), r(ci_hi), r(rv), r(rv_alpha), r(table), and optional r(contour).
end
