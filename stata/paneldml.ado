*! version 0.1.0  20dec2026  Panel-Native Double Machine Learning (Rust SPI Core)
program define paneldml, eclass
    version 17.0
    if replay() {
        if "`e(cmd)'" != "paneldml" error 301
        ereturn display `0'
        exit
    }

    gettoken subcmd 0 : 0, parse(" ,")
    local subcmd = lower(trim("`subcmd'"))
    if !inlist("`subcmd'", "plpr", "plpiv", "irm", "lpdml", "staggered_did", "abdml", "ppml", "ipcw") {
        di as error "Invalid subcommand '`subcmd''. Must be one of: plpr, plpiv, irm, lpdml, staggered_did, abdml, ppml, ipcw."
        exit 198
    }

    gettoken depvar   0 : 0, parse(" (,")
    gettoken treatvar 0 : 0, parse(" (,")
    confirm numeric variable `depvar' `treatvar'
    gettoken ctrl_block 0 : 0, match(paren)
    if "`paren'" != "(" {
        di as error "Control variables must be enclosed in parentheses."
        exit 198
    }
    unab controls : `ctrl_block'

    local instruments ""
    gettoken next_tok rest_check : 0, match(paren2)
    if "`paren2'" == "(" {
        unab instruments : `next_tok'
        local 0 `"`rest_check'"'
    }

    syntax [if] [in], [ Absorb(string) ID(varlist min=2 max=2) FEStrategy(string) ///
        ESTimand(string) Cohort(varname) OBServed(varname) ///
        Kfolds(integer 4) Lags(integer 2) Horizon(integer 4) ///
        VCE(string) Jackknife Seed(integer 42) Level(cilevel) ]

    if "`festrategy'" == "" local festrategy "within"
    if "`estimand'" == ""   local estimand "ate"
    if "`vce'" == ""        local vce "cluster"
    local vce_cmd : word 1 of `vce'
    local jk_flag = cond("`jackknife'" != "", 1, 0)

    * Resolve unit and time identifiers from id() or first two terms of absorb()
    if "`id'" != "" {
        local unitvar : word 1 of `id'
        local timevar : word 2 of `id'
    }
    else if "`absorb'" != "" {
        local unitvar : word 1 of `absorb'
        local timevar : word 2 of `absorb'
    }
    else {
        di as error "Specify either id(unitvar timevar) or absorb(unitvar timevar)."
        exit 198
    }
    confirm variable `unitvar' `timevar'

    if "`subcmd'" == "plpiv" & "`instruments'" == "" {
        di as error "paneldml plpiv requires excluded instruments in a second parenthesized block."
        exit 198
    }
    if "`subcmd'" == "staggered_did" & "`cohort'" == "" {
        di as error "paneldml staggered_did requires cohort(varname)."
        exit 198
    }
    if "`subcmd'" == "ipcw" & "`observed'" == "" {
        di as error "paneldml ipcw requires observed(varname)."
        exit 198
    }

    marksample touse
    markout `touse' `depvar' `treatvar' `controls' `instruments' `cohort' `observed' `unitvar' `timevar'
    quietly count if `touse'
    local n_obs = r(N)
    if `n_obs' < 4 {
        di as error "Insufficient non-missing observations for paneldml (`n_obs')."
        exit 2001
    }

    * Encode unit and time identifiers into 0-based integer indices
    * (staggered_did shifts both timevar and cohort to the same 0-based period index)
    tempvar uid_g tid_g cohort_g
    quietly egen long `uid_g' = group(`unitvar') if `touse'
    quietly replace `uid_g' = `uid_g' - 1 if `touse'
    if "`subcmd'" == "staggered_did" {
        quietly summarize `timevar' if `touse', meanonly
        local t_min = r(min)
        quietly gen long `tid_g' = `timevar' - `t_min' if `touse'
        quietly gen long `cohort_g' = cond(`cohort' > 0, `cohort' - `t_min', 0) if `touse'
    }
    else {
        quietly egen long `tid_g' = group(`timevar') if `touse'
        quietly replace `tid_g' = `tid_g' - 1 if `touse'
    }

    local n_x : word count `controls'
    local n_z : word count `instruments'

    local extra_vars ""
    if "`subcmd'" == "plpiv" {
        local extra_vars "`instruments'"
    }
    else if "`subcmd'" == "staggered_did" {
        local extra_vars "`cohort_g'"
    }
    else if "`subcmd'" == "ipcw" {
        local extra_vars "`observed'"
    }

    local plugin_vars "`depvar' `treatvar' `uid_g' `tid_g' `controls' `extra_vars'"
    paneldml_ensure_plugin

    * Dispatch using exact positional arguments expected by crates/paneldml-stata/src/lib.rs
    if "`subcmd'" == "plpr" {
        plugin call paneldml_plugin `plugin_vars' if `touse', ///
            "plpr" "`n_x'" "`festrategy'" "`vce_cmd'" "`kfolds'" "`seed'" "`jk_flag'"
    }
    else if "`subcmd'" == "plpiv" {
        plugin call paneldml_plugin `plugin_vars' if `touse', ///
            "plpiv" "`n_x'" "`n_z'" "`seed'"
    }
    else if "`subcmd'" == "irm" {
        plugin call paneldml_plugin `plugin_vars' if `touse', ///
            "irm" "`n_x'" "`estimand'" "`seed'"
    }
    else if "`subcmd'" == "lpdml" {
        plugin call paneldml_plugin `plugin_vars' if `touse', ///
            "lpdml" "`n_x'" "`horizon'" "`seed'"
    }
    else if "`subcmd'" == "staggered_did" {
        plugin call paneldml_plugin `plugin_vars' if `touse', ///
            "staggered_did" "`n_x'" "`seed'"
    }
    else if "`subcmd'" == "abdml" {
        plugin call paneldml_plugin `plugin_vars' if `touse', ///
            "abdml" "`n_x'" "`lags'" "`kfolds'" "`seed'"
    }
    else if "`subcmd'" == "ppml" {
        plugin call paneldml_plugin `plugin_vars' if `touse', ///
            "ppml" "`n_x'" "`kfolds'" "`seed'"
    }
    else if "`subcmd'" == "ipcw" {
        plugin call paneldml_plugin `plugin_vars' if `touse', ///
            "ipcw" "`n_x'" "`festrategy'" "`kfolds'" "`seed'"
    }

    * Collect results from SPI scalars/matrices and post to e()
    tempname b V
    if "`subcmd'" == "lpdml" {
        capture confirm matrix paneldml_irf
        if _rc == 0 {
            matrix `b' = paneldml_irf[1..., 1]'
            local nh = rowsof(paneldml_irf)
            matrix `V' = J(`nh', `nh', 0)
            local hnames ""
            forvalues i = 1/`nh' {
                local hidx = `i' - 1
                matrix `V'[`i', `i'] = paneldml_irf[`i', 2]^2
                local hnames "`hnames' h`hidx'"
            }
            matrix colnames `b' = `hnames'
            matrix rownames `V' = `hnames'
            matrix colnames `V' = `hnames'
            ereturn post `b' `V', esample(`touse') depname(`depvar') obs(`n_obs')
            capture ereturn scalar joint_p = scalar(paneldml_joint_p)
            ereturn scalar max_horizon = `horizon'
        }
    }
    else {
        local theta = scalar(paneldml_theta)
        local se    = scalar(paneldml_se)
        matrix `b' = (`theta')
        matrix `V' = (`se'^2)
        matrix colnames `b' = `treatvar'
        matrix rownames `V' = `treatvar'
        matrix colnames `V' = `treatvar'
        ereturn post `b' `V', esample(`touse') depname(`depvar') obs(`n_obs')
        capture ereturn scalar f_stat     = scalar(paneldml_f_stat)
        capture ereturn scalar ar_p       = scalar(paneldml_ar_p)
        capture ereturn scalar pretrend_p = scalar(paneldml_pretrend_p)
        capture ereturn scalar n_zeros    = scalar(paneldml_n_zeros)
        capture ereturn scalar ess        = scalar(paneldml_ess)
    }

    ereturn local cmd        "paneldml"
    ereturn local subcmd     "`subcmd'"
    ereturn local controls   "`controls'"
    ereturn local festrategy "`festrategy'"
    ereturn local vcetype    "`vce_cmd'"
    ereturn local unitvar    "`unitvar'"
    ereturn local timevar    "`timevar'"
    ereturn display, level(`level')
end
