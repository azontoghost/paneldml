## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new release.
* Tested via GitHub Actions (`R CMD check --as-cran --no-manual`) on:
  - Ubuntu (R release)
  - macOS (R release, arm64)
  - Windows (R release, Rtools x86_64-pc-windows-gnu)

## Notes for CRAN reviewers

* `paneldml` wraps a pure-Rust numerical core (`paneldml-core` using `faer` and `rayon`, no external BLAS/LAPACK).
* All Rust crate dependencies are vendored offline in `src/rust/vendor.tar.xz` with full crate authorship and license attribution in `inst/AUTHORS`.
* `Makevars` and `Makevars.win` cap `CARGO_BUILD_JOBS=2` during CRAN checks and remove temporary `.cargo` and `src/rust/vendor` directories after compilation.
* `SystemRequirements: Cargo (rustc package manager), rustc (>= 1.78)`.
