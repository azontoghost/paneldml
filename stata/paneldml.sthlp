{smcl}
{* *! version 0.1.0  09dec2026 — SMCL Help Manifest (4 help files)}
{p2colset 1 18 20 2}
{p2col:{bf:paneldml.sthlp}}Main estimation: plpr, plpiv, irm, lpdml, abdml, ppml, ipcw (eclass){p_end}
{p2col:{bf:paneldml_sens.sthlp}}Panel OVB sensitivity, RV/RV_alpha, benchmark(), contour (rclass){p_end}
{p2col:{bf:paneldml_diag.sthlp}}Orthogonality, leverage, AR(1), and Pesaran CD diagnostics (rclass){p_end}
{p2col:{bf:paneldml_cate.sthlp}}Moderator BLP, GATES calibration, simultaneous bands, and CLAN (rclass){p_end}
{p2colreset}

* Pre-release SMCL validation loop (catches unmatched tags or line-width wraps):
foreach f in paneldml paneldml_sens paneldml_diag paneldml_cate {
    translate "stata/`f'.sthlp" "stata/`f'_check.txt", translator(smcl2txt) replace
}

* Complete 5-line applied Stata workflow:
paneldml irm y treat (x1 x2 x3 x4), absorb(firm_id year) festrategy(cre) ///
    resampling(two_way_kfold) kfolds(5 4) vce(cluster firm_id year) seed(42)

paneldml_cate blp x1 firm_size, boot(2000) weights(mammen)
paneldml_cate gates, ngroups(5) boot(2000) plot saving(fig_gates.gph) ///
    genproxy(cate_hat) gengroup(cate_q5)
tabstat x1 x2 firm_size if inlist(cate_q5, 1, 5), by(cate_q5) stat(mean sd n)
paneldml_diag
paneldml_sens, r2y(0.05) r2d(0.05)
