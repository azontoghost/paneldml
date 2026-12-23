*! paneldml_example.do — Runnable examples using official webuse datasets and paneldml_sample.dta
version 17.0
clear all
set varabbrev off

* ---------------------------------------------------------------------------
* 1. Official Stata dataset: webuse grunfeld (PLPR + Diagnostics + OVB + CATE)
* ---------------------------------------------------------------------------
webuse grunfeld, clear
paneldml plpr invest mvalue (kstock), absorb(company year) id(company year) ///
    festrategy(within) vce(cluster) kfolds(4) seed(42)

paneldml_diag
paneldml_sens, r2y(0.05) r2d(0.05) null(0)
paneldml_cate blp kstock

* ---------------------------------------------------------------------------
* 2. Official Stata dataset: webuse abdata (Dynamic Panel ABDML)
* ---------------------------------------------------------------------------
webuse abdata, clear
paneldml abdml n w (k ys), id(id year) lags(2) kfolds(4) seed(42)

* ---------------------------------------------------------------------------
* 3. Ancillary sample dataset: paneldml_sample.dta (All 8 estimators)
* ---------------------------------------------------------------------------
capture findfile paneldml_sample.dta
if _rc == 0 {
    use "`r(fn)'", clear
}
else {
    capture use paneldml_sample.dta, clear
    if _rc != 0 {
        clear
        set seed 2026
        set obs 600
        gen long firm_id = ceil(_n / 12)
        bysort firm_id: gen int year = 2009 + _n
        gen double x1 = rnormal()
        gen double x2 = rnormal()
        gen double x3 = rnormal()
        gen double x4 = rnormal()
        gen double z1 = rnormal()
        gen double firm_size = 1 + 9 * mod(firm_id, 10) / 10
        gen double d = 0.6 * z1 + 0.4 * x1 - 0.3 * x2 + rnormal(0, 0.7)
        quietly summarize d, detail
        gen byte d_bin = (d > r(p50))
        gen double y = 1.5 * d + 0.9 * x1 - 0.5 * x2 + 0.3 * x3 + rnormal(0, 0.6)
        gen int cohort = cond(mod(firm_id, 4) == 0, 0, cond(mod(firm_id, 4) == 1, 2014, cond(mod(firm_id, 4) == 2, 2016, 2018)))
        gen long patents = rpoisson(exp(0.2 + 0.4 * d + 0.3 * x1))
        replace patents = 0 if runiform() < 0.25
        gen byte observed = (runiform() > 0.08)
    }
}

* Partially Linear Panel Regression (TWFE & Interactive Fixed Effects)
paneldml plpr y d (x1 x2 x3 x4), absorb(firm_id year) id(firm_id year) festrategy(within) kfolds(4) seed(42)
paneldml plpr y d (x1 x2 x3 x4), id(firm_id year) festrategy(ife) kfolds(4) seed(42)

* Panel IV
paneldml plpiv y d (x1 x2 x3 x4) (z1), id(firm_id year) seed(42)

* Binary-Treatment Interactive Panel Model (ATE & ATT)
paneldml irm y d_bin (x1 x2 x3 x4), id(firm_id year) estimand(ate) seed(42)

* Dynamic Local Projection DML
paneldml lpdml y d (x1 x2 x3 x4), id(firm_id year) horizon(4) seed(42)

* Staggered Difference-in-Differences
paneldml staggered_did y d_bin (x1 x2 x3 x4), id(firm_id year) cohort(cohort) seed(42)

* Dynamic Panel Arellano-Bover FOD (ABDML)
paneldml abdml y d (x1 x2 x3 x4), id(firm_id year) lags(2) kfolds(4) seed(42)

* Zero-Preserving Poisson / Gravity DML
paneldml ppml patents d (x1 x2 x3 x4), id(firm_id year) kfolds(4) seed(42)

* Attrition-Robust IPCW Panel DML
paneldml ipcw y d (x1 x2 x3 x4), id(firm_id year) observed(observed) festrategy(within) kfolds(4) seed(42)

* Post-estimation diagnostics, OVB sensitivity, and CATE heterogeneity
paneldml plpr y d (x1 x2 x3 x4), absorb(firm_id year) id(firm_id year) festrategy(within) kfolds(4) seed(42)
paneldml_diag
paneldml_sens, r2y(0.05) r2d(0.05) contour
paneldml_cate blp firm_size
paneldml_cate gates firm_size, ngroups(4) gengroup(cate_q4)
paneldml_cate policy_tree firm_size, depth(2) cost(0) genaction(treat_opt)
