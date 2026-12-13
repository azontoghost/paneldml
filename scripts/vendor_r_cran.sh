#!/usr/bin/env bash
# scripts/vendor_r_cran.sh
# Bundles paneldml-core and all Rust crate dependencies into r/src/rust/vendor.tar.xz,
# writes r/src/rust/vendor-config.toml (consumed by r/src/Makevars & Makevars.win),
# and generates r/inst/AUTHORS in compliance with CRAN Repository Policy.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
R_DIR="${ROOT_DIR}/r"
R_RUST_DIR="${R_DIR}/src/rust"

echo "[1/6] Syncing standalone paneldml-core into r/src/rust/paneldml-core..."
rm -rf "${R_RUST_DIR}/paneldml-core" "${R_RUST_DIR}/vendor" "${R_RUST_DIR}/vendor.tar.xz" "${R_RUST_DIR}/vendor-config.toml"
mkdir -p "${R_RUST_DIR}/paneldml-core" "${R_DIR}/inst"
cp -R "${ROOT_DIR}/crates/paneldml-core/Cargo.toml" "${ROOT_DIR}/crates/paneldml-core/src" "${R_RUST_DIR}/paneldml-core/"

echo "[2/6] Syncing paneldml-r Rust sources..."
cp -R "${ROOT_DIR}/crates/paneldml-r/src" "${R_RUST_DIR}/"

echo "[3/6] Rewriting path dependency for standalone CRAN build..."
sed -i.bak 's|path = "../paneldml-core"|path = "./paneldml-core"|g' "${R_RUST_DIR}/Cargo.toml"
rm -f "${R_RUST_DIR}/Cargo.toml.bak"

echo "[4/6] Running cargo vendor and emitting vendor-config.toml..."
(
  cd "${R_RUST_DIR}"
  cargo vendor --locked vendor > vendor-config.toml
)

echo "[5/6] Generating r/inst/AUTHORS from cargo metadata..."
cargo metadata --manifest-path "${R_RUST_DIR}/Cargo.toml" --format-version 1 \
  | python3 -c '
import json, sys
m = json.load(sys.stdin)
lines = ["Authors of vendored Rust crates in src/rust/vendor.tar.xz:\n"]
for p in sorted(m["packages"], key=lambda x: x["name"]):
    authors = ", ".join(p.get("authors") or ["(see crate repository)"])
    lic = p.get("license") or "see crate LICENSE"
    lines.append(f"  - {p[\"name\"]} {p[\"version\"]} ({lic}): {authors}")
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
' "${R_DIR}/inst/AUTHORS"

echo "[6/6] Compressing vendor.tar.xz (XZ -9e) and purging uncompressed vendor/target..."
(
  cd "${R_RUST_DIR}"
  tar -cJf vendor.tar.xz vendor
  rm -rf vendor target
)

chmod +x "${R_DIR}/cleanup" "${R_DIR}/cleanup.win" 2>/dev/null || true
echo "Done: ${R_RUST_DIR}/vendor.tar.xz ($(du -h "${R_RUST_DIR}/vendor.tar.xz" | cut -f1))"
