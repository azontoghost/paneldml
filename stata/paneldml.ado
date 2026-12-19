*! version 0.1.0  09dec2026  Panel-Native Double Machine Learning (Rust SPI Core)
program define paneldml, eclass
    version 17.0
    if replay() {
        if "`e(cmd)'" != "paneldml" error 301
        ereturn display `0'
        exit
    }

    gettoken subcmd 0 : 0, parse(" ,")
    local subcmd = lower(trim("`subcmd'"))
    if !inlist("`subcmd'", "plpr", "plpiv", "irm", "lpdml", "abdml", "ppml", "ipcw") {
        di as error "Invalid subcommand '`subcmd''. Must be one of: plpr, plpiv, irm, lpdml, abdml, ppml, ipcw."
        exit 198
    }

    gettoken depvar   0 : 0, parse(" (,")
    gettoken treatvar 0 : 0, parse(" (,")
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

    syntax [if] [in], Absorb(string) [ ID(varlist min=2 max=2) FEStrategy(string) ///
        MLY(string) MLD(string) RESampling(string) Kfolds(numlist integer >=2 min=1 max=2) ///
        EMbargo(integer 0) REPS(integer 1) VCE(string) Boot(integer 0) ///
        Weights(string) Horizon(integer 4) Seed(integer 42) Level(cilevel) ]

    if "`festrategy'" == "" local festrategy "cre"
    if "`mly'" == ""        local mly "rust_lasso"
    if "`mld'" == ""        local mld "rust_lasso"
    if "`resampling'" == "" local resampling "two_way_kfold"
    if "`kfolds'" == ""     local kfolds "5 5"
    if "`weights'" == ""    local weights "mammen"

    marksample touse
    markout `touse' `depvar' `treatvar' `controls' `instruments'

    * Encode absorb() and cluster() terms (including industry#year interactions) into 0-based long IDs
    * ... (omitted boilerplate: generates uid_g, tid_g, fe_vars, cl_vars)

    paneldml_ensure_plugin

    local plugin_vars "`depvar' `treatvar' `controls' `instruments' `uid_g' `tid_g' `fe_vars' `cl_vars'"
    local meta_counts "`n_x' `n_z' `n_fe' `n_cl'"
    local algo_flags  "`festrategy' `resampling' `k_unit' `k_time' `embargo' `reps' `seed' `horizon'"
    local vce_flags   "`vcetype' `boot' `weights'"
    local out_handles "`b' `V' `s_r2_y' `s_r2_d' `s_rmse_y' `s_rmse_d' `s_min_cl' `s_boot_lo' `s_boot_hi'"

    plugin call paneldml_plugin `plugin_vars' if `touse', ///
        "`subcmd'" "`meta_counts'" "`algo_flags'" "`vce_flags'" "`mly'" "`mld'" "`out_handles'"

    ereturn post `b' `V', esample(`touse') depname(`depvar') obs(`n_obs')
    ereturn scalar N_clust  = scalar(`s_min_cl')
    ereturn scalar r2_y     = scalar(`s_r2_y')
    ereturn scalar r2_d     = scalar(`s_r2_d')
    if "`subcmd'" == "lpdml" ereturn scalar max_horizon = `horizon'

    ereturn local cmd        "paneldml"
    ereturn local subcmd     "`subcmd'"
    ereturn local cache_id   "`_paneldml_cache_id'"
    ereturn local controls   "`controls'"
    ereturn local festrategy "`festrategy'"
    ereturn local resampling "`resampling'"
    ereturn local vcetype    "`vcetype'"
    ereturn display, level(`level')
end

program define paneldml_ensure_plugin
    capture program list paneldml_plugin
    if _rc == 0 exit
    local os = lower("`c(os)'")
    local mach = lower("`c(machine_type)'")
    local arch "linux64"
    if "`os'" == "windows" local arch "win64"
    else if "`os'" == "macosx" local arch = cond(strpos("`mach'", "arm") > 0 | strpos("`mach'", "apple") > 0, "mac_arm64", "mac_x86_64")
    program define paneldml_plugin, plugin using("paneldml_`arch'.plugin")
end
