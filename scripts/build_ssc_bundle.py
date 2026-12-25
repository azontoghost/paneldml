#!/usr/bin/env python3
"""Build a verified flat Stata SSC Archive bundle and email draft from GitHub release assets."""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

PLUGINS = (
    "paneldml_win64.plugin",
    "paneldml_mac_arm64.plugin",
    "paneldml_mac_x86_64.plugin",
    "paneldml_linux64.plugin",
)

STATA_SOURCES = (
    "paneldml.ado",
    "paneldml_ensure_plugin.ado",
    "paneldml_sens.ado",
    "paneldml_diag.ado",
    "paneldml_cate.ado",
    "paneldml.sthlp",
    "paneldml_sens.sthlp",
    "paneldml_diag.sthlp",
    "paneldml_cate.sthlp",
    "paneldml_sample.dta",
    "paneldml_example.do",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "paneldml-ssc-builder"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def parse_sha256sums(text: str) -> dict[str, str]:
    sums: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            digest = parts[0].lower()
            filename = parts[-1].lstrip("*")
            sums[filename] = digest
    return sums


def build_flat_ssc_pkg(pkg_text: str) -> str:
    existing = set(pkg_text.splitlines())
    lines = pkg_text.rstrip("\n").splitlines()
    for plugin in PLUGINS:
        entry = f"f {plugin}"
        if entry not in existing:
            lines.append(entry)
    return "\n".join(lines) + "\n"


def build_email_draft(zip_name: str, src_zip_name: str, tag: str, base_url: str, sums: dict[str, str]) -> str:
    plugin_links = "\n".join(
        f"- {p}\n  URL:    {base_url}/{p}\n  SHA256: {sums[p]}"
        for p in PLUGINS
    )
    return f"""To: baum@bc.edu
Subject: SSC submission: paneldml

Dear Prof. Baum,

Please find attached the SSC Archive submission package `{src_zip_name}` for `paneldml` ({tag}), a Stata 17.0+ package backed by a compiled pure-Rust core (`paneldml-core`) via the Stata Plugin Interface (SPI).

Per SSC submission guidelines, `.pkg` and `stata.toc` files are omitted from the archive so SSC can generate the `.pkg` from the RePEc metadata below. Additionally, because Google Mail / Workspace rejects `.zip` attachments containing compiled native libraries (`.plugin` DLL/SO/dylib), `{src_zip_name}` contains only the 9 plain-text `.ado` and `.sthlp` files, and the 4 precompiled Rust SPI plugins are linked directly from our immutable GitHub Release `{tag}` below.

RePEc / SSC Metadata
--------------------
Package-Name:          paneldml
Short-Title:           Panel-Native Double/Debiased Machine Learning
Version:               {tag}
Requires:              Stata 17.0
External-Dependencies: None (self-contained; no external SSC packages required)
Author-Name:           Samuel Asumadu Sarkodie
Author-Affiliation:    El99Link Research and Technologies LTD, Kumasi, Ghana
Author-Email:          asumadusarkodiesamuel@yahoo.com
Author-ORCID:          https://orcid.org/0000-0001-5035-5983
Repository:            https://github.com/azontoghost/paneldml
DOI:                   https://doi.org/10.5281/zenodo.25454749

Abstract
--------
paneldml implements Panel-Native Double/Debiased Machine Learning (DML) backed by a multi-threaded compiled Rust core (paneldml-core). It supports Partially Linear Panel Regression (PLPR), Panel IV (PLPIV), Interactive Panel Models (IRM), Dynamic Local Projection DML (LPDML), Dynamic Panel Forward Orthogonal Deviations (ABDML), Staggered DiD (StaggeredDiD), Poisson/Gravity DML (PPML_DML), Attrition-Robust IPCW (IPCW_Panel), and CATE heterogeneity analysis (BLP / GATES / CLAN) with fold-isolated HDFE absorption, Correlated Random Effects (CRE), Bai (2009) Interactive Fixed Effects (IFE), leakage-free two-way panel cross-fitting, multi-way Cameron-Gelbach-Miller clustering, Driscoll-Kraay / Panel Newey-West HAC variance estimators, and multi-way wild cluster multiplier bootstraps.

Keywords: double machine learning, panel data, fixed effects, interactive fixed effects, multi-way clustering, local projections, wild cluster bootstrap, heterogeneous treatment effects

Citation
--------
Sarkodie, S. A. (2026). paneldml: Panel-Native Double/Debiased Machine Learning with High-Dimensional Fixed Effects and Multi-Way Inference (Version {tag}) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25454749

Attached Archive Contents (`{src_zip_name}` — 11 lowercase files; no .pkg, .toc, or .plugin)
-----------------------------------------------------------------------------------------------
- paneldml.ado, paneldml.sthlp
- paneldml_ensure_plugin.ado
- paneldml_sens.ado, paneldml_sens.sthlp
- paneldml_diag.ado, paneldml_diag.sthlp
- paneldml_cate.ado, paneldml_cate.sthlp
- paneldml_sample.dta (ancillary 50-firm x 12-year labeled sample panel)
- paneldml_example.do (runnable examples via `webuse grunfeld`, `webuse abdata`, and `paneldml_sample.dta`)

Compiled Stata SPI Plugins (GitHub Release `{tag}`, SHA256-verified)
----------------------------------------------------------------------
{plugin_links}
- Checksums: {base_url}/SHA256SUMS.txt

You may either mirror the 4 `.plugin` binaries from the release URLs above as standard `f` lines in the SSC `.pkg` manifest, or host only the 9 `.ado`/`.sthlp` files (on first run, `paneldml_ensure_plugin.ado` automatically downloads the matching platform `.plugin` into `PLUS/p/`).

Best regards,
Samuel Asumadu Sarkodie
El99Link Research and Technologies LTD, Kumasi, Ghana
asumadusarkodiesamuel@yahoo.com
https://orcid.org/0000-0001-5035-5983
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Stata SSC Archive zip and email draft.")
    parser.add_argument("--tag", default="v0.1.0", help="GitHub release tag (default: v0.1.0)")
    parser.add_argument("--repo", default="azontoghost/paneldml", help="GitHub owner/repo")
    parser.add_argument("--out-dir", default="submission/ssc", help="Output directory")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    stata_dir = root / "stata"
    out_dir = (root / args.out_dir).resolve()
    plugins_dir = out_dir / "plugins"
    out_dir.mkdir(parents=True, exist_ok=True)
    plugins_dir.mkdir(parents=True, exist_ok=True)

    base_url = f"https://github.com/{args.repo}/releases/download/{args.tag}"
    sums_path = out_dir / f"release_{args.tag}_SHA256SUMS.txt"
    download_file(f"{base_url}/SHA256SUMS.txt", sums_path)
    expected_sums = parse_sha256sums(sums_path.read_text(encoding="utf-8"))

    for plugin in PLUGINS:
        if plugin not in expected_sums:
            raise SystemExit(f"Missing {plugin} in release SHA256SUMS.txt")
        plugin_path = plugins_dir / plugin
        if not plugin_path.exists() or sha256_file(plugin_path) != expected_sums[plugin]:
            print(f"Downloading {plugin} from {args.tag}...")
            download_file(f"{base_url}/{plugin}", plugin_path)
        actual = sha256_file(plugin_path)
        if actual != expected_sums[plugin]:
            raise SystemExit(f"SHA256 mismatch for {plugin}: expected {expected_sums[plugin]}, got {actual}")
        print(f"Verified {plugin}: {actual}")

    zip_name = f"paneldml_ssc_{args.tag}.zip"
    zip_path = out_dir / zip_name
    src_zip_name = f"paneldml_ssc_{args.tag}_src.zip"
    src_zip_path = out_dir / src_zip_name

    with zipfile.ZipFile(src_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in STATA_SOURCES:
            zf.write(stata_dir / fname, arcname=fname)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in STATA_SOURCES:
            zf.write(stata_dir / fname, arcname=fname)
        for plugin in PLUGINS:
            zf.write(plugins_dir / plugin, arcname=plugin)

    checksum_lines = [
        f"{sha256_file(src_zip_path)}  {src_zip_name}",
        f"{sha256_file(zip_path)}  {zip_name}",
    ]
    for plugin in PLUGINS:
        checksum_lines.append(f"{sha256_file(plugins_dir / plugin)}  plugins/{plugin}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    email_path = out_dir / "ssc_email_to_baum.txt"
    email_path.write_text(
        build_email_draft(zip_name, src_zip_name, args.tag, base_url, expected_sums),
        encoding="utf-8",
    )

    print(f"Built email-safe SSC source zip: {src_zip_path}")
    print(f"Built full SSC bundle:           {zip_path}")
    print(f"Wrote email draft:               {email_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
