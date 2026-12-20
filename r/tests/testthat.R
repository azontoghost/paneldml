# r/tests/testthat.R
if (requireNamespace("testthat", quietly = TRUE)) {
  library(testthat)
  library(paneldml)

  Sys.setenv(RAYON_NUM_THREADS = "2")
  test_check("paneldml")
}
