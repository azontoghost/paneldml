{smcl}
{* *! version 0.2.0  20dec2026}{...}
{viewerjumpto "Syntax" "paneldml##syntax"}{...}
{viewerjumpto "Description" "paneldml##description"}{...}
{viewerjumpto "Options" "paneldml##options"}{...}
{viewerjumpto "Examples" "paneldml##examples"}{...}
{viewerjumpto "Stored results" "paneldml##results"}{...}
{viewerjumpto "Author" "paneldml##author"}{...}
{title:Title}

{p2colset 5 18 20 2}{...}
{p2col:{hi:paneldml} {hline 2}}Panel-native Double/Debiased Machine Learning (Rust SPI core){p_end}
{p2colreset}{...}

{marker syntax}{...}
{title:Syntax}

{p 8 16 2}
{cmd:paneldml} {it:subcmd} {depvar} {it:treatvar} {cmd:(}{varlist:controls}{cmd:)}
[{cmd:(}{varlist:instruments}{cmd:)}] {ifin}
{cmd:,} [{it:options}]

{synoptset 26 tabbed}{...}
{synopthdr:subcmd}
{synoptline}
{synopt:{opt plpr}}Partially Linear Panel Regression (HDFE / CRE / IFE){p_end}
{synopt:{opt plpiv}}Partially Linear Panel Instrumental Variables{p_end}
{synopt:{opt irm}}Interactive Regression Model for binary treatments (ATE / ATT){p_end}
{synopt:{opt lpdml}}Dynamic Local Projection DML with horizon-safe embargoes{p_end}
{synopt:{opt staggered_did}}Staggered-adoption doubly robust event-study DiD{p_end}
{synopt:{opt abdml}}Arellano-Bover Helmert Forward Orthogonal Deviations DML{p_end}
{synopt:{opt ppml}}Zero-preserving HDFE Poisson Pseudo-ML DML{p_end}
{synopt:{opt ipcw}}Attrition-robust Inverse Probability of Censoring Weighting DML{p_end}
{synoptline}

{synopthdr:options}
{synoptline}
{synopt:{opt id(unitvar timevar)}}panel unit and time identifiers{p_end}
{synopt:{opt a:bsorb(varlist)}}fixed-effect / panel identifiers (first two used if {opt id()} omitted){p_end}
{synopt:{opt fes:trategy(string)}}fixed-effect strategy: {opt within} (default), {opt cre}, {opt cre_twoway}, {opt ife}, {opt none}{p_end}
{synopt:{opt est:imand(string)}}target estimand for {opt irm}: {opt ate} (default) or {opt att}{p_end}
{synopt:{opt c:ohort(varname)}}treatment adoption cohort variable (required for {opt staggered_did}){p_end}
{synopt:{opt obs:erved(varname)}}non-missing selection indicator (required for {opt ipcw}){p_end}
{synopt:{opt k:folds(#)}}number of cross-fitting folds (default {cmd:4}){p_end}
{synopt:{opt l:ags(#)}}number of dynamic instrument lags for {opt abdml} (default {cmd:2}){p_end}
{synopt:{opt h:orizon(#)}}maximum impulse-response horizon for {opt lpdml} (default {cmd:4}){p_end}
{synopt:{opt vce(string)}}covariance estimator: {opt cluster} (default), {opt driscoll_kraay}, {opt newey_west}{p_end}
{synopt:{opt j:ackknife}}apply split-panel jackknife debiasing{p_end}
{synopt:{opt s:eed(#)}}deterministic ChaCha8 PRNG seed (default {cmd:42}){p_end}
{synopt:{opt level(#)}}confidence level; default is {cmd:level(95)}{p_end}
{synoptline}

{marker description}{...}
{title:Description}

{pstd}
{cmd:paneldml} estimates causal effects in longitudinal panels using Panel-Native
Double/Debiased Machine Learning backed by a compiled, multi-threaded pure-Rust
core ({cmd:paneldml-core}) via the Stata Plugin Interface (SPI). Cross-fitting,
fixed-effect absorption, and nuisance learning are strictly fold-isolated to
prevent cross-fold leakage. On first invocation, {cmd:paneldml} automatically
downloads the precompiled Rust plugin matching your operating system and CPU
architecture if it is not already on Stata's {cmd:adopath}.

{pstd}
Related post-estimation commands: {helpb paneldml_sens}, {helpb paneldml_diag},
and {helpb paneldml_cate}.

{marker examples}{...}
{title:Examples}

{pstd}Setup using official Stata dataset ({cmd:webuse grunfeld}):{p_end}
{phang2}{cmd:. webuse grunfeld, clear}{p_end}
{phang2}{cmd:. paneldml plpr invest mvalue (kstock), absorb(company year) id(company year) festrategy(within) kfolds(4) seed(42)}{p_end}
{phang2}{cmd:. paneldml_diag}{p_end}
{phang2}{cmd:. paneldml_sens, r2y(0.05) r2d(0.05)}{p_end}
{phang2}{cmd:. paneldml_cate blp kstock}{p_end}

{pstd}Dynamic panel Arellano-Bover FOD using {cmd:webuse abdata}:{p_end}
{phang2}{cmd:. webuse abdata, clear}{p_end}
{phang2}{cmd:. paneldml abdml n w (k ys), id(id year) lags(2) kfolds(4) seed(42)}{p_end}

{pstd}Full estimator suite using the ancillary sample dataset ({cmd:paneldml_sample.dta}):{p_end}
{phang2}{cmd:. use paneldml_sample.dta, clear}{p_end}
{phang2}{cmd:. paneldml plpr y d (x1 x2 x3 x4), id(firm_id year) festrategy(ife)}{p_end}
{phang2}{cmd:. paneldml plpiv y d (x1 x2 x3 x4) (z1), id(firm_id year)}{p_end}
{phang2}{cmd:. paneldml lpdml y d (x1 x2 x3 x4), id(firm_id year) horizon(4)}{p_end}
{phang2}{cmd:. paneldml ppml patents d (x1 x2 x3 x4), id(firm_id year)}{p_end}
{phang2}{cmd:. do paneldml_example.do}{p_end}

{marker results}{...}
{title:Stored results}

{pstd}
{cmd:paneldml} stores the following in {cmd:e()}:

{synoptset 20 tabbed}{...}
{p2col 5 20 24 2: Scalars}{p_end}
{synopt:{cmd:e(N)}}number of observations{p_end}
{synopt:{cmd:e(f_stat)}}first-stage F-statistic ({opt plpiv}, {opt abdml}){p_end}
{synopt:{cmd:e(ar_p)}}Anderson-Rubin p-value ({opt plpiv}){p_end}
{synopt:{cmd:e(pretrend_p)}}joint pre-trend test p-value ({opt staggered_did}){p_end}
{synopt:{cmd:e(joint_p)}}joint IRF p-value ({opt lpdml}){p_end}
{synopt:{cmd:e(n_zeros)}}count of zero outcomes ({opt ppml}){p_end}
{synopt:{cmd:e(ess)}}effective sample size ({opt ipcw}){p_end}

{p2col 5 20 24 2: Macros & Matrices}{p_end}
{synopt:{cmd:e(cmd)}}{cmd:paneldml}{p_end}
{synopt:{cmd:e(subcmd)}}estimator subcommand{p_end}
{synopt:{cmd:e(b)}}coefficient vector{p_end}
{synopt:{cmd:e(V)}}variance-covariance matrix{p_end}

{marker author}{...}
{title:Author & Citation}

{pstd}
Samuel Asumadu Sarkodie, El99Link Research and Technologies LTD, Kumasi, Ghana{break}
Email: {browse "mailto:asumadusarkodiesamuel@yahoo.com":asumadusarkodiesamuel@yahoo.com}{break}
ORCID: {browse "https://orcid.org/0000-0001-5035-5983":0000-0001-5035-5983}{break}
DOI: {browse "https://doi.org/10.5281/zenodo.25454749":10.5281/zenodo.25454749}{break}
Repository: {browse "https://github.com/azontoghost/paneldml":https://github.com/azontoghost/paneldml}
{p_end}

{pstd}
Citation: Sarkodie, S. A. (2026). {it:paneldml: Panel-Native Double/Debiased Machine Learning with High-Dimensional Fixed Effects and Multi-Way Inference} (Version v0.1.0) [Computer software]. Zenodo. {browse "https://doi.org/10.5281/zenodo.25454749":https://doi.org/10.5281/zenodo.25454749}
{p_end}
