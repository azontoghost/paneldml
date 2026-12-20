{smcl}
{* *! version 0.1.0  20dec2026}{...}
{title:Title}

{p2colset 5 20 22 2}{...}
{p2col:{hi:paneldml_diag} {hline 2}}Automated nuisance, AR(1), and Pesaran CD diagnostics for {cmd:paneldml}{p_end}
{p2colreset}{...}

{title:Syntax}

{p 8 16 2}
{cmd:paneldml_diag}

{title:Description}

{pstd}
{cmd:paneldml_diag} audits the most recent {cmd:paneldml} estimation by reporting
out-of-fold nuisance R^2 for the outcome and treatment equations, residual AR(1)
serial correlation, and Pesaran's Cross-Sectional Dependence (CD) test statistic.

{title:Stored results}

{synoptset 20 tabbed}{...}
{p2col 5 20 24 2: Scalars}{p_end}
{synopt:{cmd:r(r2_y)}}out-of-fold outcome nuisance R^2{p_end}
{synopt:{cmd:r(r2_d)}}out-of-fold treatment nuisance R^2{p_end}
{synopt:{cmd:r(ar1_eps)}}residual AR(1) autocorrelation coefficient{p_end}
{synopt:{cmd:r(cd_eps)}}Pesaran CD test statistic{p_end}

{title:Examples}

{phang2}{cmd:. webuse grunfeld, clear}{p_end}
{phang2}{cmd:. paneldml plpr invest mvalue (kstock), absorb(company year) id(company year) kfolds(4) seed(42)}{p_end}
{phang2}{cmd:. paneldml_diag}{p_end}

{title:See also}

{pstd}
{helpb paneldml}, {helpb paneldml_sens}, {helpb paneldml_cate}
{p_end}
