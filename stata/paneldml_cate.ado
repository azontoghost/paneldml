*! version 0.1.0  20dec2026  CATE_Panel: Moderator BLP, GATES, and PolicyTree
program define paneldml_cate, rclass
    version 17.0
    if "`e(cmd)'" != "paneldml" {
        di as error "paneldml_cate requires a prior paneldml estimation."
        exit 301
    }

    gettoken subcmd 0 : 0, parse(" ,")
    local subcmd = lower(trim("`subcmd'"))
    if !inlist("`subcmd'", "blp", "gates", "policy_tree") {
        di as error "Use 'paneldml_cate blp', 'paneldml_cate gates', or 'paneldml_cate policy_tree'."
        exit 198
    }

    paneldml_ensure_plugin

    if "`subcmd'" == "blp" {
        syntax varlist(numeric min=1 max=1)
        tempvar y_dum d_dum u_dum t_dum
        quietly gen double `y_dum' = 0
        quietly gen double `d_dum' = 0
        quietly gen double `u_dum' = 0
        quietly gen double `t_dum' = 0
        plugin call paneldml_plugin `y_dum' `d_dum' `u_dum' `t_dum' `varlist' if e(sample), "cate_blp" "5"
        return scalar het_p = scalar(paneldml_blp_het_p)
        capture confirm matrix paneldml_blp
        if _rc == 0 return matrix blp = paneldml_blp
        di as text _n "PanelDML CATE Moderator BLP (`varlist')"
        di as text "{hline 48}"
        di as text "  Joint Heterogeneity p-val : " as result %9.4f return(het_p)
        di as text "{hline 48}"
    }
    else if "`subcmd'" == "gates" {
        syntax varlist(numeric min=1 max=1) [, Ngroups(integer 4) GENgroup(name)]
        tempvar y_dum d_dum u_dum t_dum
        quietly gen double `y_dum' = 0
        quietly gen double `d_dum' = 0
        quietly gen double `u_dum' = 0
        quietly gen double `t_dum' = 0
        if "`gengroup'" != "" {
            quietly gen double `gengroup' = . if e(sample)
            plugin call paneldml_plugin `y_dum' `d_dum' `u_dum' `t_dum' `varlist' `gengroup' if e(sample), "cate_gates" "`ngroups'" "5" "6"
        }
        else {
            plugin call paneldml_plugin `y_dum' `d_dum' `u_dum' `t_dum' `varlist' if e(sample), "cate_gates" "`ngroups'" "5" "0"
        }
        return scalar tb_diff = scalar(paneldml_gates_tb)
        return scalar het_p   = scalar(paneldml_gates_het_p)
        di as text _n "PanelDML Sorted GATES (`ngroups' groups, proxy `varlist')"
        di as text "{hline 52}"
        di as text "  Top-minus-Bottom (G`ngroups'-G1) : " as result %9.4f return(tb_diff)
        di as text "  Joint Heterogeneity p-val  : " as result %9.4f return(het_p)
        di as text "{hline 52}"
    }
    else if "`subcmd'" == "policy_tree" {
        syntax varlist(numeric min=1 max=1) [, Depth(integer 2) Cost(real 0) GENaction(name)]
        tempvar y_dum d_dum u_dum t_dum
        quietly gen double `y_dum' = 0
        quietly gen double `d_dum' = 0
        quietly gen double `u_dum' = 0
        quietly gen double `t_dum' = 0
        if "`genaction'" != "" {
            quietly gen double `genaction' = . if e(sample)
            plugin call paneldml_plugin `y_dum' `d_dum' `u_dum' `t_dum' `varlist' `genaction' if e(sample), "policy_tree" "`depth'" "`cost'" "5" "6"
        }
        else {
            plugin call paneldml_plugin `y_dum' `d_dum' `u_dum' `t_dum' `varlist' if e(sample), "policy_tree" "`depth'" "`cost'" "5" "0"
        }
        return scalar value = scalar(paneldml_policy_val)
        return scalar se    = scalar(paneldml_policy_se)
        return scalar gain  = scalar(paneldml_policy_gain)
        return scalar share = scalar(paneldml_policy_share)
        di as text _n "PanelDML Auditable Policy Tree (depth `depth', cost `cost')"
        di as text "{hline 52}"
        di as text "  Policy Value V(pi)        : " as result %9.4f return(value) as text " (SE = " as result %7.4f return(se) as text ")"
        di as text "  Gain over Always-Treat    : " as result %9.4f return(gain)
        di as text "  Treated Share             : " as result %9.4f return(share)
        di as text "{hline 52}"
    }
end
