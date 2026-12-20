{smcl}
{* *! version 0.1.0  20dec2026}{...}
{title:Title}

{p2colset 5 20 22 2}{...}
{p2col:{hi:paneldml_sens} {hline 2}}Clustered omitted-variable bias (OVB) sensitivity analysis for {cmd:paneldml}{p_end}
{p2colreset}{...}

{title:Syntax}

{p 8 16 2}
{cmd:paneldml_sens} [{cmd:,} {opt r2y(#)} {opt r2d(#)} {opt null(#)} {opt con:tour}]

{synoptset 20 tabbed}{...}
{synopthdr:options}
{synoptline}
{synopt:{opt r2y(#)}}hypothesized partial R^2 of omitted confounder with outcome (default {cmd:0.05}){p_end}
{synopt:{opt r2d(#)}}hypothesized partial R^2 of omitted confounder with treatment (default {cmd:0.05}){p_end}
{synopt:{opt null(#)}}null hypothesis value for robustness values (default {cmd:0}){p_end}
{synopt:{opt con:tour}}also compute 2D sensitivity contour matrix {cmd:r(contour)}{p_end}
{synoptline}

{title:Description}

{pstd}
{cmd:paneldml_sens} computes Chernozhukov et al. (2022) omitted-variable bias
robustness values ({cmd:RV} and {cmd:RV_alpha}) and clustered confidence bounds
following {cmd:paneldml plpr} or {cmd:paneldml lpdml}.

{title:Stored results}

{synoptset 20 tabbed}{...}
{p2col 5 20 24 2: Scalars & Matrices}{p_end}
{synopt:{cmd:r(rv)}}robustness value (q = 1){p_end}
{synopt:{cmd:r(rv_alpha)}}robustness value at alpha = 0.05{p_end}
{synopt:{cmd:r(bound_lo)}}adjusted lower bound{p_end}
{synopt:{cmd:r(bound_hi)}}adjusted upper bound{p_end}
{synopt:{cmd:r(contour)}}2D contour grid (when {opt contour} is specified){p_end}

{title:Examples}

{phang2}{cmd:. webuse grunfeld, clear}{p_end}
{phang2}{cmd:. paneldml plpr invest mvalue (kstock), absorb(company year) id(company year) kfolds(4) seed(42)}{p_end}
{phang2}{cmd:. paneldml_sens, r2y(0.05) r2d(0.05) null(0) contour}{p_end}

{title:See also}

{pstd}
{helpb paneldml}, {helpb paneldml_diag}, {helpb paneldml_cate}
{p_end}
