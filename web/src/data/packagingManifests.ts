export interface PackagingManifestFile {
  id: string;
  label: string;
  path: string;
  language: 'toml' | 'r' | 'makefile' | 'c' | 'bash' | 'text';
  badge: string;
  summary: string;
  code: string;
}

export interface BuildVerificationStep {
  order: string;
  title: string;
  target: string;
  command: string;
  rationale: string;
}

export interface CompatibilityPin {
  crates: string;
  version: string;
  title: string;
  rationale: string;
}

export interface CranChecklistItem {
  id: string;
  title: string;
  target: string;
  detail: string;
  snippet?: string;
}

export const CARGO_PYTHON_MANIFESTS: PackagingManifestFile[] = [
  {
    id: 'workspace_cargo',
    label: 'Cargo.toml',
    path: 'Cargo.toml',
    language: 'toml',
    badge: 'Workspace Root',
    summary:
      'Locks compatible crate versions across all 4 crates; default-members = ["crates/paneldml-core"] lets bare cargo test/clippy pass without Python, R, or Stata SDKs installed.',
    code: `# Cargo.toml
[workspace]
resolver = "2"
members = [
    "crates/paneldml-core",
    "crates/paneldml-py",
    "crates/paneldml-r",
    "crates/paneldml-stata",
]
default-members = ["crates/paneldml-core"]

[workspace.package]
version = "0.1.0"
edition = "2021"
rust-version = "1.78"
authors = ["Samuel Asumadu Sarkodie <asumadusarkodiesamuel@yahoo.com>"]
license = "MIT OR Apache-2.0"
repository = "https://github.com/azontoghost/paneldml"
homepage = "https://github.com/azontoghost/paneldml"

[workspace.dependencies]
# Core pure-Rust numerics (zero external BLAS/LAPACK linking)
faer = "0.20"
rayon = "1.10"
rand = "0.8"
rand_chacha = "0.3"
thiserror = "2.0"
bytemuck = "1.18"

# Host FFI bridges
pyo3 = "0.23"
numpy = "0.23"
extendr-api = "0.7"
cc = "1.1"

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
strip = "debuginfo"`,
  },
  {
    id: 'core_cargo',
    label: 'paneldml-core',
    path: 'crates/paneldml-core/Cargo.toml',
    language: 'toml',
    badge: 'Pure-Rust Core',
    summary:
      'Explicit metadata fields (not .workspace = true) let scripts/vendor_r_cran.sh copy paneldml-core standalone into r/src/rust/ for offline CRAN builds without rewriting package metadata.',
    code: `# crates/paneldml-core/Cargo.toml
[package]
name = "paneldml-core"
version = "0.1.0"
edition = "2021"
rust-version = "1.78"
description = "Pure-Rust core for Panel-Native Double/Debiased Machine Learning (HDFE, IFE, multi-way CGM/HAC VCE, wild bootstrap, and CATE)."
authors = ["Samuel Asumadu Sarkodie <asumadusarkodiesamuel@yahoo.com>"]
license = "MIT OR Apache-2.0"
repository = "https://github.com/azontoghost/paneldml"

[lib]
name = "paneldml_core"
path = "src/lib.rs"

[dependencies]
faer = { workspace = true }
rayon = { workspace = true }
rand = { workspace = true }
rand_chacha = { workspace = true }
thiserror = { workspace = true }`,
  },
  {
    id: 'py_cargo',
    label: 'paneldml-py',
    path: 'crates/paneldml-py/Cargo.toml',
    language: 'toml',
    badge: 'PyO3 cdylib',
    summary:
      'Gates extension-module behind a feature enabled by maturin so cargo check -p paneldml-py succeeds without libpython linker errors while shipping abi3-py39 wheels.',
    code: `# crates/paneldml-py/Cargo.toml
[package]
name = "paneldml-py"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
authors.workspace = true
license.workspace = true
repository.workspace = true
description = "PyO3 and rust-numpy Python bindings for paneldml-core."

[lib]
name = "_paneldml_rs"
crate-type = ["cdylib"]

[features]
default = []
extension-module = ["pyo3/extension-module"]

[dependencies]
paneldml-core = { path = "../paneldml-core" }
faer = { workspace = true }
pyo3 = { workspace = true, features = ["abi3-py39"] }
numpy = { workspace = true }`,
  },
  {
    id: 'r_cargo',
    label: 'paneldml-r',
    path: 'crates/paneldml-r/Cargo.toml',
    language: 'toml',
    badge: 'extendr staticlib',
    summary:
      'Builds libpaneldml.a static library via extendr-api 0.7 and bytemuck 1.18 for zero-copy R column-major matrix interop.',
    code: `# crates/paneldml-r/Cargo.toml
[package]
name = "paneldml-r"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
authors.workspace = true
license.workspace = true
repository.workspace = true
description = "extendr R bindings for paneldml-core."

[lib]
name = "paneldml"
crate-type = ["staticlib"]

[dependencies]
paneldml-core = { path = "../paneldml-core" }
extendr-api = { workspace = true }
faer = { workspace = true }
bytemuck = { workspace = true }`,
  },
  {
    id: 'stata_cargo',
    label: 'paneldml-stata',
    path: 'crates/paneldml-stata/Cargo.toml',
    language: 'toml',
    badge: 'Stata SPI cdylib',
    summary:
      'Compiles the official Stata Plugin Interface C shim via cc 1.1 in build.rs and exports stata_call and pginit from a native cdylib.',
    code: `# crates/paneldml-stata/Cargo.toml
[package]
name = "paneldml-stata"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
authors.workspace = true
license.workspace = true
repository.workspace = true
description = "Stata Plugin Interface (SPI) cdylib bindings for paneldml-core."
build = "build.rs"

[lib]
name = "paneldml_stata"
crate-type = ["cdylib"]

[dependencies]
paneldml-core = { path = "../paneldml-core" }
faer = { workspace = true }

[build-dependencies]
cc = { workspace = true }`,
  },
  {
    id: 'pyproject',
    label: 'pyproject.toml',
    path: 'python/pyproject.toml',
    language: 'toml',
    badge: 'PyPI / Maturin',
    summary:
      'Points maturin directly to ../crates/paneldml-py/Cargo.toml, builds paneldml._paneldml_rs as a single abi3-py39 wheel per platform, and organizes optional data/ml/plot/dev extras.',
    code: `# python/pyproject.toml
[build-system]
requires = ["maturin>=1.7,<2.0"]
build-backend = "maturin"

[project]
name = "paneldml"
version = "0.1.0"
description = "Panel-Native Double/Debiased Machine Learning with HDFE, Interactive Fixed Effects, Multi-Way Clustering, and Wild Bootstrap in Rust."
readme = "../README.md"
requires-python = ">=3.9"
license = { text = "MIT OR Apache-2.0" }
authors = [
    { name = "Samuel Asumadu Sarkodie", email = "asumadusarkodiesamuel@yahoo.com" },
]
keywords = [
    "econometrics",
    "double-machine-learning",
    "panel-data",
    "causal-inference",
    "fixed-effects",
    "cate",
    "local-projections",
]
classifiers = [
    "Development Status :: 4 - Beta",
    "Intended Audience :: Science/Research",
    "License :: OSI Approved :: MIT License",
    "License :: OSI Approved :: Apache Software License",
    "Programming Language :: Rust",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Topic :: Scientific/Engineering :: Mathematics",
]
dependencies = [
    "numpy>=1.24",
    "scipy>=1.10",
]

[project.optional-dependencies]
data = [
    "pandas>=2.0",
    "polars>=1.0",
    "pyarrow>=14.0",
]
ml = [
    "scikit-learn>=1.3",
    "lightgbm>=4.0",
    "xgboost>=2.0",
]
plot = [
    "matplotlib>=3.7",
]
dev = [
    "pytest>=8.0",
    "pytest-cov>=5.0",
    "ruff>=0.6",
    "mypy>=1.11",
    "pandas>=2.0",
    "scikit-learn>=1.3",
    "matplotlib>=3.7",
]

[project.urls]
Homepage = "https://github.com/azontoghost/paneldml"
Repository = "https://github.com/azontoghost/paneldml"
Issues = "https://github.com/azontoghost/paneldml/issues"

[tool.maturin]
manifest-path = "../crates/paneldml-py/Cargo.toml"
python-source = "src"
module-name = "paneldml._paneldml_rs"
features = ["extension-module"]
strip = true

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra -q"`,
  },
];

export const CRAN_R_MANIFESTS: PackagingManifestFile[] = [
  {
    id: 'r_description',
    label: 'DESCRIPTION',
    path: 'r/DESCRIPTION',
    language: 'text',
    badge: 'CRAN Metadata',
    summary:
      'Declares rustc (>= 1.78) + Cargo SystemRequirements, Copyright pointing to inst/AUTHORS for bundled Rust crates, MIT + file LICENSE, and mlr3/ggplot2/testthat Suggests.',
    code: `Package: paneldml
Title: Panel-Native Double/Debiased Machine Learning
Version: 0.1.0
Authors@R: person(
    given = "Samuel Asumadu",
    family = "Sarkodie",
    role = c("aut", "cre"),
    email = "asumadusarkodiesamuel@yahoo.com",
    comment = c(ORCID = "0000-0001-5035-5983")
  )
Description: Implements Panel-Native Double/Debiased Machine Learning (DML)
    backed by a pure-Rust linear algebra core ('faer'). Supports fold-isolated
    high-dimensional fixed effects (HDFE), correlated random effects (CRE),
    Bai interactive fixed effects (IFE), leakage-free panel cross-fitting,
    multi-way Cameron-Gelbach-Miller and Driscoll-Kraay variance-covariance
    estimation, simultaneous wild cluster multiplier bootstraps, and CATE
    heterogeneity analysis (BLP, GATES, CLAN).
Copyright: see inst/AUTHORS for bundled Rust crate copyrights
License: MIT + file LICENSE
Encoding: UTF-8
RoxygenNote: 7.3.2
Depends:
    R (>= 4.1.0)
Imports:
    stats,
    utils
Suggests:
    ggplot2,
    mlr3,
    mlr3learners,
    patchwork,
    testthat (>= 3.0.0)
Config/testthat/edition: 3
SystemRequirements: Cargo (rustc package manager), rustc (>= 1.78)
URL: https://github.com/azontoghost/paneldml
BugReports: https://github.com/azontoghost/paneldml/issues`,
  },
  {
    id: 'r_namespace',
    label: 'NAMESPACE',
    path: 'r/NAMESPACE',
    language: 'r',
    badge: 'S3 & DynLib',
    summary:
      'Registers all S3 methods for paneldml_plpr, paneldml_lpdml, paneldml_bootstrap, paneldml_sensitivity, paneldml_diagnostics, paneldml_blp, and paneldml_gates, exports all 8 R entrypoints, and enables compiled symbol registration.',
    code: `# Generated by roxygen2: do not edit by hand

S3method(coef,paneldml_blp)
S3method(coef,paneldml_gates)
S3method(coef,paneldml_lpdml)
S3method(coef,paneldml_plpr)
S3method(confint,paneldml_blp)
S3method(confint,paneldml_bootstrap)
S3method(confint,paneldml_gates)
S3method(confint,paneldml_lpdml)
S3method(confint,paneldml_plpr)
S3method(plot,paneldml_diagnostics)
S3method(plot,paneldml_gates)
S3method(plot,paneldml_lpdml)
S3method(plot,paneldml_sensitivity)
S3method(print,paneldml_blp)
S3method(print,paneldml_bootstrap)
S3method(print,paneldml_diagnostics)
S3method(print,paneldml_gates)
S3method(print,paneldml_lpdml)
S3method(print,paneldml_plpr)
S3method(print,paneldml_sensitivity)
S3method(print,summary.paneldml_bootstrap)
S3method(print,summary.paneldml_diagnostics)
S3method(print,summary.paneldml_lpdml)
S3method(print,summary.paneldml_sensitivity)
S3method(summary,paneldml_blp)
S3method(summary,paneldml_bootstrap)
S3method(summary,paneldml_diagnostics)
S3method(summary,paneldml_gates)
S3method(summary,paneldml_lpdml)
S3method(summary,paneldml_plpr)
S3method(summary,paneldml_sensitivity)
S3method(vcov,paneldml_blp)
S3method(vcov,paneldml_gates)
S3method(vcov,paneldml_lpdml)
S3method(vcov,paneldml_plpr)
export(cate_blp)
export(cate_gates)
export(clan)
export(lpdml)
export(ovb_sensitivity)
export(panel_diagnostics)
export(plpr)
export(wild_bootstrap)
importFrom(stats,coef)
importFrom(stats,confint)
importFrom(stats,pnorm)
importFrom(stats,qnorm)
importFrom(stats,quantile)
importFrom(stats,sd)
importFrom(stats,vcov)
useDynLib(paneldml, .registration = TRUE)`,
  },
  {
    id: 'r_makevars',
    label: 'Makevars',
    path: 'r/src/Makevars',
    language: 'makefile',
    badge: 'Unix / macOS',
    summary:
      'Extracts offline vendor.tar.xz, redirects CARGO_HOME to a temp dir, enforces --jobs 2 on CRAN machines, builds libpaneldml.a, and removes target/vendor/.cargo in C_clean.',
    code: `TARGET_DIR = ./rust/target
LIBDIR = $(TARGET_DIR)/release
STATLIB = $(LIBDIR)/libpaneldml.a
PKG_LIBS = -L$(LIBDIR) -lpaneldml

all: C_clean

$(SHLIB): $(STATLIB)

CARGOTMP = $(CURDIR)/.cargo

$(STATLIB):
	# Unpack offline vendored crates if present (CRAN builds)
	if [ -f ./rust/vendor.tar.xz ]; then \\
		tar xf ./rust/vendor.tar.xz -C ./rust; \\
	fi
	mkdir -p $(CARGOTMP)
	if [ -f ./rust/vendor-config.toml ]; then \\
		cp ./rust/vendor-config.toml $(CARGOTMP)/config.toml; \\
	fi
	# CRAN policy: cap parallel rustc jobs to 2 unless NOT_CRAN=true
	if [ "$(NOT_CRAN)" != "true" ]; then \\
		export CARGO_BUILD_JOBS=2; \\
	fi; \\
	export CARGO_HOME="$(CARGOTMP)"; \\
	export PATH="$(PATH):$(HOME)/.cargo/bin"; \\
	cargo build --lib --release --offline \\
		--manifest-path=./rust/Cargo.toml \\
		--target-dir=$(TARGET_DIR)
	# Remove vendored sources and temporary CARGO_HOME to keep install clean
	rm -rf $(CARGOTMP) ./rust/vendor

C_clean:
	rm -Rf $(SHLIB) $(STATLIB) $(OBJECTS) $(TARGET_DIR) $(CARGOTMP) ./rust/vendor

clean:
	rm -Rf $(SHLIB) $(STATLIB) $(OBJECTS) $(TARGET_DIR) $(CARGOTMP) ./rust/vendor`,
  },
  {
    id: 'r_makevars_win',
    label: 'Makevars.win',
    path: 'r/src/Makevars.win',
    language: 'makefile',
    badge: 'Windows Rtools',
    summary:
      'Targets x86_64-pc-windows-gnu under Rtools, links required Windows system libs (-lws2_32 -ladvapi32 -luserenv -lbcrypt -lntdll), and mirrors CRAN offline --jobs 2 + C_clean rules.',
    code: `TARGET = x86_64-pc-windows-gnu
TARGET_DIR = ./rust/target
LIBDIR = $(TARGET_DIR)/$(TARGET)/release
STATLIB = $(LIBDIR)/libpaneldml.a
PKG_LIBS = -L$(LIBDIR) -lpaneldml -lws2_32 -ladvapi32 -luserenv -lbcrypt -lntdll

all: C_clean

$(SHLIB): $(STATLIB)

CARGOTMP = $(CURDIR)/.cargo

$(STATLIB):
	if [ -f ./rust/vendor.tar.xz ]; then \\
		tar xf ./rust/vendor.tar.xz -C ./rust; \\
	fi
	mkdir -p $(CARGOTMP)
	if [ -f ./rust/vendor-config.toml ]; then \\
		cp ./rust/vendor-config.toml $(CARGOTMP)/config.toml; \\
	fi
	if [ "$(NOT_CRAN)" != "true" ]; then \\
		export CARGO_BUILD_JOBS=2; \\
	fi; \\
	export CARGO_HOME="$(CARGOTMP)"; \\
	export PATH="$(PATH):$(USERPROFILE)/.cargo/bin"; \\
	cargo build --target=$(TARGET) --lib --release --offline \\
		--manifest-path=./rust/Cargo.toml \\
		--target-dir=$(TARGET_DIR)
	rm -rf $(CARGOTMP) ./rust/vendor

C_clean:
	rm -Rf $(SHLIB) $(STATLIB) $(OBJECTS) $(TARGET_DIR) $(CARGOTMP) ./rust/vendor

clean:
	rm -Rf $(SHLIB) $(STATLIB) $(OBJECTS) $(TARGET_DIR) $(CARGOTMP) ./rust/vendor`,
  },
  {
    id: 'r_entrypoint',
    label: 'entrypoint.c',
    path: 'r/src/entrypoint.c',
    language: 'c',
    badge: 'R Native Entry',
    summary:
      'Thin C trampoline preventing R from stripping the extendr initialization symbol during staticlib linking.',
    code: `// We need to forward routine registration from C to Rust
// to avoid the linker removing the static library.

void R_init_paneldml_extendr(void *dll);

void R_init_paneldml(void *dll) {
    R_init_paneldml_extendr(dll);
}`,
  },
  {
    id: 'r_cleanup',
    label: 'cleanup',
    path: 'r/cleanup',
    language: 'bash',
    badge: 'Unix Cleanup (+x)',
    summary:
      'Post-build cleanup script required by CRAN to purge src/rust/target, vendor, .cargo, and intermediate compiled artifacts.',
    code: `#!/bin/sh
rm -rf src/rust/target src/rust/vendor src/rust/.cargo src/*.o src/*.so src/*.dll`,
  },
  {
    id: 'r_cleanup_win',
    label: 'cleanup.win',
    path: 'r/cleanup.win',
    language: 'bash',
    badge: 'Win Cleanup (+x)',
    summary:
      'Windows companion cleanup script executed by R CMD INSTALL / R CMD check after building the DLL.',
    code: `#!/bin/sh
rm -rf src/rust/target src/rust/vendor src/rust/.cargo src/*.o src/*.dll`,
  },
  {
    id: 'r_buildignore',
    label: '.Rbuildignore',
    path: 'r/.Rbuildignore',
    language: 'text',
    badge: 'Tarball Filter',
    summary:
      'Excludes IDE files, uncompressed vendor/, Cargo target/, and local binaries while preserving vendor.tar.xz and vendor-config.toml in the CRAN source tarball.',
    code: `^.*\\.Rproj$
^\\.Rproj\\.user$
^src/rust/target$
^src/rust/vendor$
^src/rust/\\.cargo$
^src/.*\\.o$
^src/.*\\.so$
^src/.*\\.dll$
^README\\.Rmd$
^LICENSE\\.md$`,
  },
];

export const FIRST_BUILD_SEQUENCE: BuildVerificationStep[] = [
  {
    order: '01',
    title: 'Pure-Rust Core Test Suite',
    target: 'paneldml-core',
    command: 'cargo test --release',
    rationale:
      'Uses default-members = ["crates/paneldml-core"] so unit, integration, and proptest checks compile cleanly without Python, R, or Stata SDKs installed.',
  },
  {
    order: '02',
    title: 'Python abi3 Wheel & Import Check',
    target: 'paneldml-py + maturin',
    command:
      '(cd python && maturin develop --release) && python -c "import paneldml; print(paneldml.__version__)"',
    rationale:
      'Enables the extension-module feature via python/pyproject.toml and links paneldml._paneldml_rs into a Python >= 3.9 compatible abi3 extension.',
  },
  {
    order: '03',
    title: 'Stata SPI Native Plugin',
    target: 'paneldml-stata',
    command: 'cargo build -p paneldml-stata --release',
    rationale:
      'Compiles the official Stata Plugin Interface C shim via cc 1.1 and verifies exported stata_call and pginit symbols remain intact under strip = "debuginfo".',
  },
  {
    order: '04',
    title: 'Offline CRAN Source Tarball',
    target: 'r/ + vendor_r_cran.sh',
    command: 'bash scripts/vendor_r_cran.sh && R CMD build --no-manual r',
    rationale:
      'Vendors all Rust dependencies into r/src/rust/vendor.tar.xz, emits vendor-config.toml and r/inst/AUTHORS, and builds a 100% offline CRAN-compliant source tarball.',
  },
];

export const FULL_BUILD_VERIFICATION_SCRIPT = `# 1. Pure-Rust core unit & integration tests (no Python/R/Stata SDK required)
cargo test --release

# 2. Python abi3-py39 extension via maturin
(cd python && maturin develop --release)
python -c "import paneldml; print(paneldml.__version__)"

# 3. Stata SPI plugin (preserves stata_call and pginit symbols)
cargo build -p paneldml-stata --release

# 4. Offline R CRAN source tarball (with vendor.tar.xz + inst/AUTHORS)
bash scripts/vendor_r_cran.sh
R CMD build --no-manual r
R CMD check --as-cran paneldml_0.1.0.tar.gz`;

export const COMPATIBILITY_PINS: CompatibilityPin[] = [
  {
    crates: 'pyo3 + numpy',
    version: '0.23 / 0.23',
    title: 'Matching PyO3 & rust-numpy ABI Series',
    rationale:
      'rust-numpy 0.23 targets PyO3 0.23 exclusively. Pinning both in [workspace.dependencies] guarantees zero trait mismatch on PyReadonlyArray2 and clean abi3-py39 wheel compilation.',
  },
  {
    crates: 'rand + rand_chacha',
    version: '0.8 / 0.3',
    title: 'Stable Deterministic RNG API',
    rationale:
      'Preserves rng.gen::<f64>() across paneldml-core (avoiding rand 0.9 breaking renames to rng.random()) and locks bit-identical ChaCha8Rng streams across Python, R, and Stata.',
  },
  {
    crates: '[profile.release]',
    version: 'strip = "debuginfo"',
    title: 'FFI-Safe Binary Stripping',
    rationale:
      'Strips bulky DWARF debug info while retaining dynamic export tables—preventing strip = true from dropping Stata SPI entrypoints (stata_call, pginit) or PyInit__paneldml_rs.',
  },
];

export const CRAN_ACCEPTANCE_CHECKLIST: CranChecklistItem[] = [
  {
    id: 'cran_authors',
    title: 'Auto-Generate r/inst/AUTHORS for Bundled Rust Crates',
    target: 'r/DESCRIPTION -> Copyright: see inst/AUTHORS',
    detail:
      'CRAN reviewers require copyright attributions for every vendored Rust crate inside vendor.tar.xz. scripts/vendor_r_cran.sh runs this cargo metadata pipeline automatically before archiving:',
    snippet: `cargo metadata --manifest-path r/src/rust/Cargo.toml --format-version 1 \\
  | python3 -c '
import json, sys
m = json.load(sys.stdin)
lines = ["Authors of vendored Rust crates in src/rust/vendor.tar.xz:\\n"]
for p in sorted(m["packages"], key=lambda x: x["name"]):
    authors = ", ".join(p.get("authors") or ["(see crate repository)"])
    lic = p.get("license") or "see crate LICENSE"
    lines.append(f"  - {p[\"name\"]} {p[\"version\"]} ({lic}): {authors}")
open("r/inst/AUTHORS", "w").write("\\n".join(lines) + "\\n")
'`,
  },
  {
    id: 'cran_chmod',
    title: 'Mark Cleanup Scripts Executable in Git',
    target: 'r/cleanup & r/cleanup.win',
    detail:
      'R CMD check --as-cran flags non-executable cleanup files. Set POSIX executable bits once and commit the mode change:',
    snippet: `chmod +x r/cleanup r/cleanup.win
git update-index --chmod=+x r/cleanup r/cleanup.win`,
  },
  {
    id: 'cran_size',
    title: 'Stay Under CRAN’s 5 MB Source Tarball Ceiling',
    target: 'r/src/rust/vendor.tar.xz (~2–3 MB)',
    detail:
      'Because paneldml-core relies purely on faer, rayon, rand_chacha, and thiserror (zero C/Fortran BLAS or OpenSSL vendoring), XZ -9e compression keeps vendor.tar.xz around 2–3 MB—safely inside CRAN’s 5 MB limit without NOTE/WARNING flags.',
  },
  {
    id: 'cran_extendr_wiring',
    title: 'Register All 10 extendr Entry Points, Sync extendr-wrappers.R & Align Core Structs',
    target: 'crates/paneldml-r/src/{lib,cate}.rs · r/R/extendr-wrappers.R',
    detail:
      'lib.rs exports all 10 extendr_module! entry points (R_init_paneldml_extendr -> r/src/entrypoint.c) and shares pub(crate) zero-copy helpers with cate.rs for zero warnings. Ensure LpDmlResult exposes vcov/influence/horizon_active_indices/horizon_outcomes and RepResult exposes y_tilde/d_tilde, store data/x_terms/unit_id/time_id/clusters/source_rows on paneldml_plpr, then regenerate r/R/extendr-wrappers.R:',
    snippet: `# Regenerate r/R/extendr-wrappers.R (.Call(wrap__*)) after syncing crates/paneldml-r/src/
Rscript -e 'rextendr::document("r")'

# All 10 registered extendr_module! entry points in crates/paneldml-r/src/lib.rs:
#   fit_plpr_r, solve_superlearner_weights_r, fit_lpdml_r, wild_bootstrap_r,
#   ovb_sensitivity_r, ovb_sensitivity_benchmark_r, ovb_sensitivity_contour_r,
#   panel_diagnostics_r, estimate_moderator_blp_r, estimate_gates_r`,
  },
];
