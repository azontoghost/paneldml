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
if _rc == 0 use "`r(fn)'", clear
else use paneldml_sample.dta, clear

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
