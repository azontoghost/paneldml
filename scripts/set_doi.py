#!/usr/bin/env python3
"""Propagate a minted Zenodo/archive DOI across all paneldml packages and metadata."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

DOI_RE = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Za-z0-9]+$")


def upsert_line_after(text: str, anchor: str, new_line: str, replace_prefix: str) -> str:
    lines = text.splitlines()
    out: list[str] = []
    replaced = False
    for line in lines:
        if line.startswith(replace_prefix):
            out.append(new_line)
            replaced = True
        else:
            out.append(line)
            if not replaced and line.startswith(anchor):
                out.append(new_line)
                replaced = True
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def update_citation_cff(path: Path, doi: str) -> None:
    text = path.read_text(encoding="utf-8")
    text = upsert_line_after(text, "version:", f'doi: "{doi}"', "doi:")
    path.write_text(text, encoding="utf-8")


def update_readme(path: Path, doi: str) -> None:
    text = path.read_text(encoding="utf-8")
    badge = f"[![DOI](https://zenodo.org/badge/DOI/{doi}.svg)](https://doi.org/{doi})"
    if "zenodo.org/badge/DOI/" in text:
        text = re.sub(r"\[!\[DOI\]\(https://zenodo\.org/badge/DOI/[^)]+\)\]\(https://doi\.org/[^)]+\)", badge, text)
    else:
        text = text.replace(
            "[![GitHub Release]",
            f"{badge}\n[![GitHub Release]",
            1,
        )
    if "  doi     =" in text:
        text = re.sub(r"  doi     = \{[^}]+\},", f"  doi     = {{{doi}}},", text)
    else:
        text = text.replace(
            "  year    = {2026},",
            f"  year    = {{2026}},\n  doi     = {{{doi}}},",
            1,
        )
    path.write_text(text, encoding="utf-8")


def update_r_citation(path: Path, doi: str) -> None:
    text = path.read_text(encoding="utf-8")
    if 'doi     =' in text:
        text = re.sub(r'doi\s*=\s*"[^"]+"', f'doi     = "{doi}"', text)
    else:
        text = text.replace(
            '  url     = "https://github.com/azontoghost/paneldml"',
            f'  doi     = "{doi}",\n  url     = "https://github.com/azontoghost/paneldml"',
            1,
        )
    path.write_text(text, encoding="utf-8")


def update_r_description(path: Path, doi: str) -> None:
    text = path.read_text(encoding="utf-8")
    doi_url = f"https://doi.org/{doi}"
    if "doi.org/" in text:
        text = re.sub(r"<?https://doi\.org/[^>,\s]+>?", doi_url, text)
    else:
        text = text.replace(
            "URL: https://github.com/azontoghost/paneldml",
            f"URL: https://github.com/azontoghost/paneldml, {doi_url}",
            1,
        )
    path.write_text(text, encoding="utf-8")


def update_pyproject(path: Path, doi: str) -> None:
    text = path.read_text(encoding="utf-8")
    doi_line = f'DOI = "https://doi.org/{doi}"'
    if 'DOI = "' in text:
        text = re.sub(r'DOI = "https://doi\.org/[^"]+"', doi_line, text)
    elif "[project.urls]" in text:
        text = text.replace("[project.urls]", f"[project.urls]\n{doi_line}", 1)
    else:
        text = text.rstrip() + f"\n\n[project.urls]\n{doi_line}\n"
    path.write_text(text, encoding="utf-8")


def update_stata(pkg_path: Path, sthlp_path: Path, doi: str) -> None:
    pkg = pkg_path.read_text(encoding="utf-8")
    pkg = upsert_line_after(pkg, "d URL:", f"d DOI: https://doi.org/{doi}", "d DOI:")
    pkg_path.write_text(pkg, encoding="utf-8")

    sthlp = sthlp_path.read_text(encoding="utf-8")
    doi_smcl = f'DOI: {{browse "https://doi.org/{doi}":{doi}}}{{break}}'
    if "https://doi.org/" in sthlp:
        sthlp = re.sub(r'DOI: \{browse "https://doi\.org/[^}]+\}\{break\}', doi_smcl, sthlp)
    else:
        sthlp = sthlp.replace(
            "Repository: ",
            f"{doi_smcl}\nRepository: ",
            1,
        )
    sthlp_path.write_text(sthlp, encoding="utf-8")


def update_latex_if_present(path: Path, doi: str) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    doi_url = f"https://doi.org/{doi}"
    if "10.5281/zenodo." in text:
        text = re.sub(r"10\.5281/zenodo\.[0-9]+", doi, text)
        path.write_text(text, encoding="utf-8")
        return True
    if "https://github.com/azontoghost/paneldml" in text and "doi.org" not in text:
        text = text.replace(
            "https://github.com/azontoghost/paneldml",
            f"https://github.com/azontoghost/paneldml}} (DOI: \\url{{{doi_url}}}",
            1,
        )
        path.write_text(text, encoding="utf-8")
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Propagate minted DOI across paneldml files.")
    parser.add_argument("doi", help="Minted DOI string, e.g. 10.5281/zenodo.1234567")
    args = parser.parse_args()
    doi = args.doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    if not DOI_RE.match(doi):
        raise SystemExit(f"Invalid DOI format: {args.doi}")

    root = Path(__file__).resolve().parent.parent
    update_citation_cff(root / "CITATION.cff", doi)
    update_readme(root / "README.md", doi)
    update_r_citation(root / "r" / "inst" / "CITATION", doi)
    update_r_description(root / "r" / "DESCRIPTION", doi)
    update_pyproject(root / "python" / "pyproject.toml", doi)
    update_stata(root / "stata" / "paneldml.pkg", root / "stata" / "paneldml.sthlp", doi)
    tex_updated = update_latex_if_present(root / "paper" / "paneldml_manuscript.tex", doi)

    print(f"Updated CITATION.cff, README.md, r/inst/CITATION, r/DESCRIPTION, python/pyproject.toml, stata/* with DOI {doi}")
    if tex_updated:
        print("Also updated local paper/paneldml_manuscript.tex.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
