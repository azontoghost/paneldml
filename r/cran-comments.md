## Resubmission

This is a resubmission of `paneldml` 0.1.0 addressing the incoming pretest failure:

* Fixed `tests/testthat/test-paneldml.R` ("plpr() integrates Tier 2 mlr3 learners and SuperLearner stacking") to use `make_cre_panel()` for `fe_strategy = "cre"` instead of `make_twfe_panel()` (which included unspanned time and industry-year fixed effects).
* Verified `testthat` with `mlr3` and `mlr3learners` installed on Ubuntu, macOS, and Windows.
* Upgraded `extendr-api` to `0.9` to eliminate non-API `R_NamespaceRegistry` calls.

## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new release.
* Tested via GitHub Actions (`R CMD check --as-cran --no-manual`) on:
  - Ubuntu (R release, with `testthat`, `mlr3`, and `mlr3learners`)
  - macOS (R release, arm64, with `testthat`, `mlr3`, and `mlr3learners`)
  - Windows (R release, Rtools x86_64-pc-windows-gnu, with `testthat`, `mlr3`, and `mlr3learners`)

## Notes for CRAN reviewers

* `paneldml` wraps a pure-Rust numerical core (`paneldml-core` using `faer` and `rayon`, no external BLAS/LAPACK).
* Neither `paneldml-core` nor `paneldml-r` calls `std::process::exit()`, `_exit()`, or `abort()`; all runtime errors are propagated to R via `extendr_api::Result<T>`. Any `abort`/`exit`/`_exit` symbol flagged in `rust/target/release/libpaneldml.a` on `r-devel-linux-x86_64-debian-gcc` originates solely from Rust's standard library (`libstd`) runtime.
* All Rust crate dependencies are vendored offline in `src/rust/vendor.tar.xz` with full crate authorship and license attribution in `inst/AUTHORS`.
* `Makevars` and `Makevars.win` cap `CARGO_BUILD_JOBS=2` during CRAN checks and remove temporary `.cargo` and `src/rust/vendor` directories after compilation.
* `SystemRequirements: Cargo (rustc package manager), rustc (>= 1.78)`.
* The words flagged in `DESCRIPTION` (`ABDML`, `Arellano`, `Bover`, `Bai`, `BLP`, `CATE`, `CRE`, `DML`, `Debiased`, `Driscoll`, `Gelbach`, `HDFE`, `IFE`, `IPCW`, `Kraay`, `PPML`) are standard econometric estimator acronyms and author names.
