# Generated extendr wrappers for paneldml-r native Rust symbols

fit_plpr_r <- function(y, d, x_mat, unit_id, time_id, fe_list, cluster_list, r_callback_y, r_callback_d, config_list) {
  .Call(wrap__fit_plpr_r, y, d, x_mat, unit_id, time_id, fe_list, cluster_list, r_callback_y, r_callback_d, config_list)
}

solve_superlearner_weights_r <- function(meta_z, y, simplex) {
  .Call(wrap__solve_superlearner_weights_r, meta_z, y, simplex)
}

fit_lpdml_r <- function(y, d, x_mat, unit_id, time_id, fe_list, cluster_list, r_callback_y, r_callback_d, config_list) {
  .Call(wrap__fit_lpdml_r, y, d, x_mat, unit_id, time_id, fe_list, cluster_list, r_callback_y, r_callback_d, config_list)
}

wild_bootstrap_r <- function(influence, theta, se, cluster_list, n_boot, weights, alpha, finite_sample_scale, seed) {
  .Call(wrap__wild_bootstrap_r, influence, theta, se, cluster_list, n_boot, weights, alpha, finite_sample_scale, seed)
}

ovb_sensitivity_r <- function(y_tilde, d_tilde, cluster_list, r2_y, r2_d, theta_null, alpha) {
  .Call(wrap__ovb_sensitivity_r, y_tilde, d_tilde, cluster_list, r2_y, r2_d, theta_null, alpha)
}

ovb_sensitivity_benchmark_r <- function(y_tilde_full, d_tilde_full, y_tilde_rest, d_tilde_rest, cluster_list, mult_y, mult_d, theta_null, alpha) {
  .Call(wrap__ovb_sensitivity_benchmark_r, y_tilde_full, d_tilde_full, y_tilde_rest, d_tilde_rest, cluster_list, mult_y, mult_d, theta_null, alpha)
}

ovb_sensitivity_contour_r <- function(y_tilde, d_tilde, cluster_list, grid_y, grid_d, theta_null, alpha) {
  .Call(wrap__ovb_sensitivity_contour_r, y_tilde, d_tilde, cluster_list, grid_y, grid_d, theta_null, alpha)
}

panel_diagnostics_r <- function(y, d, y_hat, d_hat, theta, unit_id, time_id, max_cd_units, min_overlap, z_threshold, seed) {
  .Call(wrap__panel_diagnostics_r, y, d, y_hat, d_hat, theta, unit_id, time_id, max_cd_units, min_overlap, z_threshold, seed)
}

fit_plpiv_r <- function(y, d, x, z, unit_id, time_id, fe_list, cluster_list, ml_y_cb, ml_d_cb, ml_z_cb, config_list) {
  .Call(wrap__fit_plpiv_r, y, d, x, z, unit_id, time_id, fe_list, cluster_list, ml_y_cb, ml_d_cb, ml_z_cb, config_list)
}

fit_irm_r <- function(y, d, x, unit_id, time_id, cluster_list, ml_g0_cb, ml_g1_cb, ml_m_cb, config_list) {
  .Call(wrap__fit_irm_r, y, d, x, unit_id, time_id, cluster_list, ml_g0_cb, ml_g1_cb, ml_m_cb, config_list)
}

fit_staggered_did_r <- function(y, d, x, unit_id, time_id, cohort_id, ml_m_cb, ml_p_cb, config_list) {
  .Call(wrap__fit_staggered_did_r, y, d, x, unit_id, time_id, cohort_id, ml_m_cb, ml_p_cb, config_list)
}

fit_abdml_r <- function(y, d, x, unit_id, time_id, cluster_list, ml_y_cb, ml_d_cb, ml_z_cb, config_list) {
  .Call(wrap__fit_abdml_r, y, d, x, unit_id, time_id, cluster_list, ml_y_cb, ml_d_cb, ml_z_cb, config_list)
}

fit_ppml_r <- function(y, d, x, unit_id, time_id, fe_list, cluster_list, ml_y_cb, ml_d_cb, config_list) {
  .Call(wrap__fit_ppml_r, y, d, x, unit_id, time_id, fe_list, cluster_list, ml_y_cb, ml_d_cb, config_list)
}

fit_ipcw_r <- function(y, d, x, observed, unit_id, time_id, fe_list, cluster_list, ml_y_cb, ml_d_cb, ml_s_cb, config_list) {
  .Call(wrap__fit_ipcw_r, y, d, x, observed, unit_id, time_id, fe_list, cluster_list, ml_y_cb, ml_d_cb, ml_s_cb, config_list)
}

conley_vce_r <- function(scores, jacobian, lat, lon, time_id, cutoff_km) {
  .Call(wrap__conley_vce_r, scores, jacobian, lat, lon, time_id, cutoff_km)
}

dyadic_vce_r <- function(scores, jacobian, origin_id, dest_id) {
  .Call(wrap__dyadic_vce_r, scores, jacobian, origin_id, dest_id)
}

fit_policy_tree_r <- function(gamma, moderators, moderator_names, cluster_list, depth, unit_cost, min_leaf_share) {
  .Call(wrap__fit_policy_tree_r, gamma, moderators, moderator_names, cluster_list, depth, unit_cost, min_leaf_share)
}

estimate_moderator_blp_r <- function(signal_kind, primary, secondary, moderators, clusters, center_moderators, n_boot, weights, alpha, seed) {
  .Call(wrap__estimate_moderator_blp_r, signal_kind, primary, secondary, moderators, clusters, center_moderators, n_boot, weights, alpha, seed)
}

estimate_gates_r <- function(signal_kind, primary, secondary, x_features, unit_id, time_id, clusters, n_groups, n_folds, resampling, learner_kind, host_callback, n_boot, weights, alpha, seed) {
  .Call(wrap__estimate_gates_r, signal_kind, primary, secondary, x_features, unit_id, time_id, clusters, n_groups, n_folds, resampling, learner_kind, host_callback, n_boot, weights, alpha, seed)
}
