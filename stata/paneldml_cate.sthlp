{smcl}
{* *! version 0.2.0  20dec2026}{...}
{title:Title}

{p2colset 5 20 22 2}{...}
{p2col:{hi:paneldml_cate} {hline 2}}Heterogeneous treatment effects (BLP, GATES, Policy Tree) for {cmd:paneldml}{p_end}
{p2colreset}{...}

{title:Syntax}

{p 8 16 2}
{cmd:paneldml_cate} {opt blp} {varname}

{p 8 16 2}
{cmd:paneldml_cate} {opt gates} {varname} [{cmd:,} {opt n:groups(#)} {opt gen:group(newvar)}]

{p 8 16 2}
{cmd:paneldml_cate} {opt policy_tree} {varname} [{cmd:,} {opt d:epth(#)} {opt c:ost(#)} {opt gen:action(newvar)}]

{title:Description}

{pstd}
{cmd:paneldml_cate} estimates moderator Best Linear Predictors ({opt blp}),
Sorted Group Average Treatment Effects ({opt gates}), and shallow auditable
counterfactual policy trees ({opt policy_tree}) after {cmd:paneldml}.

{title:Stored results}

{synoptset 20 tabbed}{...}
{p2col 5 20 24 2: Scalars & Matrices}{p_end}
{synopt:{cmd:r(het_p)}}joint heterogeneity p-value ({opt blp}, {opt gates}){p_end}
{synopt:{cmd:r(tb_diff)}}top-minus-bottom group difference ({opt gates}){p_end}
{synopt:{cmd:r(blp)}}BLP coefficient matrix ({opt blp}){p_end}
{synopt:{cmd:r(value)}}estimated policy welfare V(pi) ({opt policy_tree}){p_end}
{synopt:{cmd:r(se)}}clustered standard error of policy value ({opt policy_tree}){p_end}
{synopt:{cmd:r(gain)}}welfare gain over always-treat ({opt policy_tree}){p_end}
{synopt:{cmd:r(share)}}treated share under optimal tree ({opt policy_tree}){p_end}

{title:See also}

{pstd}
{helpb paneldml}, {helpb paneldml_sens}, {helpb paneldml_diag}
{p_end}
