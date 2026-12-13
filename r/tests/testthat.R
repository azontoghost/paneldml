# r/tests/testthat.R
library(testthat)
library(paneldml)

Sys.setenv(RAYON_NUM_THREADS = "2")
test_check("paneldml")
