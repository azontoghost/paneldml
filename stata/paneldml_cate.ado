*! version 0.1.0  09dec2026  CATE_Panel: Moderator BLP & GATES with Simultaneous Wild-Bootstrap Bands
program define paneldml_cate, rclass
    version 17.0
    if "`e(cmd)'" != "paneldml" {
        di as error "paneldml_cate requires a prior paneldml estimation."
        exit 301
    }
    if !inlist("`e(subcmd)'", "plpr", "irm", "lpdml") {
        di as error "paneldml_cate is supported after plpr, irm, or lpdml."
        exit 198
    }

    gettoken subcmd 0 : 0, parse(" ,")
    local subcmd = lower(trim("`subcmd'"))
    if !inlist("`subcmd'", "blp", "gates") {
        di as error "Use 'paneldml_cate blp' or 'paneldml_cate gates'."
        exit 198
    }
    _paneldml_cate_ensure_plugin
    if "`subcmd'" == "blp" _paneldml_cate_blp `0'
    else                    _paneldml_cate_gates `0'
    return add
end

* Subcommand 1: paneldml_cate blp varlist [, horizon(#) nocenter boot(2000) weights(mammen) level(95) seed(42)]
* Calls: plugin call paneldml_plugin `varlist', "cate_blp" "`blp_params'" "`out_handles'"
* Returns: r(table) [(q+1) x 7], r(V), r(crit_simultaneous), r(p_joint_het), r(N), r(N_clust)

* Subcommand 2: paneldml_cate gates [varlist] [, ngroups(5) mlcate(rust_lasso) ridge(1.0)
*   resampling() kfolds(5 5) boot(2000) weights(mammen) genproxy(newvar) gengroup(newvar) plot saving()]
* Calls: plugin call paneldml_plugin `varlist' `out_vars', "cate_gates" "`gates_params'" "`learner_flags'" "`out_handles'"
* Returns: r(gates) [G x 9], r(V), r(beta_ate), r(beta_het), r(p_het), r(tb_diff), r(tb_p), r(p_joint_het)

* Publication-ready GATES plot with simultaneous uniform band + pointwise CI + ATE dashed line:
*   twoway (rcap Sim_Lo Sim_Hi Group, lcolor(navy%45) lwidth(medthick)) ///
*          (rcap Pt_Lo Pt_Hi Group, lcolor(navy) lwidth(medium)) ///
*          (connected Gamma Group, lcolor(navy) mcolor(navy) msymbol(O)), ///
*          yline(`ate_val', lpattern(dash) lcolor(cranberry)) xlabel(1(1)`ngroups')
