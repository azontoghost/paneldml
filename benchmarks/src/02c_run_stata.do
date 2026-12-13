* benchmarks/src/02c_run_stata.do
version 18.0
clear all
set more off

args dgp reps
if "`dgp'" == "" local dgp "dgp1"
if "`reps'" == "" local reps 500
local z95 = invnormal(0.975)
local theta_true = 1.5

tempname posth
postfile `posth' str8 dgp int rep str8 engine str24 method int horizon ///
    double(theta_true theta_hat se ci_lo ci_hi wall_sec) ///
    using "results/stata_`dgp'.dta", replace

forvalues r = 1/`reps' {
    local rpad : display %04.0f `r'
    use "data/`dgp'/rep_`rpad'.dta", clear
    unab xvars : x*

    * 1. reghdfe TWFE benchmark
    timer clear 1
    timer on 1
    qui reghdfe y d `xvars', absorb(unit_id time_id) vce(cluster unit_id time_id)
    timer off 1
    qui timer list 1
    post `posth' ("`dgp'") (`r') ("stata") ("reghdfe_twfe") (0) ///
        (`theta_true') (_b[d]) (_se[d]) (_b[d] - `z95'*_se[d]) (_b[d] + `z95'*_se[d]) (r(t1))

    * 2. Stata ddml (standard partialing-out with clustered folds + cvlasso)
    timer clear 2
    timer on 2
    qui ddml init partial, kfolds(5) fcluster(unit_id) reps(1)
    qui ddml E[Y|X]: cvlasso y `xvars'
    qui ddml E[D|X]: cvlasso d `xvars'
    qui ddml crossfit
    qui ddml estimate, vce(cluster unit_id)
    timer off 2
    qui timer list 2
    post `posth' ("`dgp'") (`r') ("stata") ("stata_ddml_cvlasso") (0) ///
        (`theta_true') (_b[d]) (_se[d]) (_b[d] - `z95'*_se[d]) (_b[d] + `z95'*_se[d]) (r(t2))

    * 3. paneldml Stata SPI plugin
    local festrat "within"
    if "`dgp'" == "dgp2" local festrat "cre"
    if "`dgp'" == "dgp4" local festrat "ife"
    timer clear 3
    timer on 3
    qui paneldml plpr y d (`xvars'), absorb(unit_id time_id) ///
        festrategy(`festrat') mly(rust_lasso) mld(rust_lasso) ///
        resampling(two_way_kfold) kfolds(5 4) reps(1) seed(`r') ///
        vce(cluster unit_id time_id)
    timer off 3
    qui timer list 3
    post `posth' ("`dgp'") (`r') ("stata") ("paneldml_`festrat'") (0) ///
        (`theta_true') (_b[d]) (_se[d]) (_b[d] - `z95'*_se[d]) (_b[d] + `z95'*_se[d]) (r(t3))
}
postclose `posth'
