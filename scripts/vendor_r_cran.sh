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

echo "[2/6] Syncing paneldml-r Rust sources and Cargo.toml..."
cp "${ROOT_DIR}/crates/paneldml-r/Cargo.toml" "${R_RUST_DIR}/Cargo.toml"
cp -R "${ROOT_DIR}/crates/paneldml-r/src" "${R_RUST_DIR}/"

echo "[3/6] Rewriting workspace & path dependencies for standalone CRAN build..."
python3 - "${ROOT_DIR}/Cargo.toml" "${R_RUST_DIR}/Cargo.toml" "${R_RUST_DIR}/paneldml-core/Cargo.toml" <<'PY'
import pathlib, re, sys, tomllib

root_toml = tomllib.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
ws_pkg = root_toml.get("workspace", {}).get("package", {})
ws_deps = root_toml.get("workspace", {}).get("dependencies", {})

def fmt_dep(spec):
    if isinstance(spec, str):
        return f'"{spec}"'
    parts = []
    for k, v in spec.items():
        if isinstance(v, bool):
            parts.append(f'{k} = {"true" if v else "false"}')
        elif isinstance(v, list):
            items = ", ".join(f'"{x}"' for x in v)
            parts.append(f"{k} = [{items}]")
        else:
            parts.append(f'{k} = "{v}"')
    return "{ " + ", ".join(parts) + " }"

for path_str in sys.argv[2:]:
    p = pathlib.Path(path_str)
    if not p.exists():
        continue
    text = p.read_text(encoding="utf-8")
    text = text.replace('path = "../paneldml-core"', 'path = "./paneldml-core"')
    for k, v in ws_pkg.items():
        if isinstance(v, list):
            val = "[" + ", ".join(f'"{x}"' for x in v) + "]"
        else:
            val = f'"{v}"'
        text = re.sub(rf'^{re.escape(k)}\.workspace\s*=\s*true\b', f'{k} = {val}', text, flags=re.M)
    for k, v in ws_deps.items():
        text = re.sub(rf'^({re.escape(k)}\s*=\s*)\{{\s*workspace\s*=\s*true\s*\}}', rf'\g<1>{fmt_dep(v)}', text, flags=re.M)
    if path_str.endswith("/rust/Cargo.toml") and "[workspace]" not in text:
        text = text.rstrip() + "\n\n[workspace]\n"
    if path_str.endswith("/rust/Cargo.toml") and "[profile.release]" not in text:
        text = text.rstrip() + '\n\n[profile.release]\nopt-level = 3\nlto = "thin"\ncodegen-units = 1\n'
    p.write_text(text, encoding="utf-8")
PY

echo "[4/6] Running cargo vendor and emitting vendor-config.toml..."
(
  cd "${R_RUST_DIR}"
  cargo vendor vendor > vendor-config.toml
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
    pname, pver = p["name"], p["version"]
    lines.append(f"  - {pname} {pver} ({lic}): {authors}")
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
