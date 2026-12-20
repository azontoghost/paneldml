*! version 0.1.0  20dec2026  Nuisance Orthogonalization, AR(1), and Pesaran CD Diagnostics
program define paneldml_diag, rclass
    version 17.0
    if "`e(cmd)'" != "paneldml" error 301

    paneldml_ensure_plugin
    plugin call paneldml_plugin, "diagnostics"

    return scalar cd_eps  = scalar(paneldml_cd_eps)
    return scalar ar1_eps = scalar(paneldml_ar1_eps)
    return scalar r2_y    = scalar(paneldml_r2_y)
    return scalar r2_d    = scalar(paneldml_r2_d)

    di as text _n "PanelDML Diagnostics"
    di as text "{hline 44}"
    di as text "  Outcome R^2        : " as result %9.4f return(r2_y)
    di as text "  Treatment R^2      : " as result %9.4f return(r2_d)
    di as text "  AR(1) residual rho : " as result %9.4f return(ar1_eps)
    di as text "  Pesaran CD stat    : " as result %9.4f return(cd_eps)
    di as text "{hline 44}"
end
