*! version 0.1.0  20dec2026  Chernozhukov et al. (2022) Panel OVB Sensitivity Analysis
program define paneldml_sens, rclass
    version 17.0
    if "`e(cmd)'" != "paneldml" error 301
    if !inlist("`e(subcmd)'", "plpr", "lpdml") error 198

    syntax [, r2y(real 0.05) r2d(real 0.05) NUll(real 0) CONtour]

    paneldml_ensure_plugin
    plugin call paneldml_plugin, "sensitivity" "`r2y'" "`r2d'" "`null'"

    return scalar rv       = scalar(paneldml_rv)
    return scalar rv_alpha = scalar(paneldml_rv_alpha)
    return scalar bound_lo = scalar(paneldml_bound_lo)
    return scalar bound_hi = scalar(paneldml_bound_hi)

    if "`contour'" != "" {
        plugin call paneldml_plugin, "sensitivity_contour"
        capture confirm matrix paneldml_contour
        if _rc == 0 return matrix contour = paneldml_contour
    }

    di as text _n "PanelDML OVB Sensitivity (r2_y = " %5.3f `r2y' ", r2_d = " %5.3f `r2d' ")"
    di as text "{hline 50}"
    di as text "  RV (q = 1)         : " as result %9.4f return(rv)
    di as text "  RV (alpha = 0.05)  : " as result %9.4f return(rv_alpha)
    di as text "  Adjusted Bounds    : [" as result %8.4f return(bound_lo) as text ", " as result %8.4f return(bound_hi) as text "]"
    di as text "{hline 50}"
end
