"""Synchronize generated benchmark artifacts to the web workbench and audit hygiene."""
from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_BENCH = ROOT / "benchmarks" / "results" / "real_benchmarks.json"
DST_BENCH = ROOT / "web" / "src" / "data" / "realBenchmarks.json"

BANNED_PATTERNS = [
    re.compile(r"white-background\s+luxury\s+editorial", re.IGNORECASE),
    re.compile(r"luxury\s+editorial\s+design\s+system", re.IGNORECASE),
    re.compile(r"luxury\s+editorial", re.IGNORECASE),
]


def scan_banned_labels() -> list[tuple[str, int, str]]:
    hits: list[tuple[str, int, str]] = []
    targets: list[pathlib.Path] = []
    for base in (ROOT / "web" / "src", ROOT / "python", ROOT / "paper", ROOT / "benchmarks"):
        if base.exists():
            targets.extend(
                p for p in base.rglob("*")
                if p.is_file() and p.suffix in {".ts", ".tsx", ".css", ".py", ".md", ".tex", ".bib"}
            )
    readme = ROOT / "README.md"
    if readme.is_file():
        targets.append(readme)
    for p in targets:
        text = p.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), start=1):
            for pat in BANNED_PATTERNS:
                if pat.search(line):
                    hits.append((str(p.relative_to(ROOT)), idx, line.strip()))
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync real benchmark JSON to web workbench and audit branding strings.")
    parser.add_argument("--check", action="store_true", help="Verify sync state without mutating web data.")
    args = parser.parse_args()

    if not SRC_BENCH.exists():
        if args.check:
            if not DST_BENCH.exists():
                print(f"ERROR: Missing web benchmark data at {DST_BENCH}", file=sys.stderr)
                return 1
            import json
            json.loads(DST_BENCH.read_text(encoding="utf-8"))
        else:
            print(f"ERROR: Missing benchmark source at {SRC_BENCH}", file=sys.stderr)
            return 1
    else:
        src_text = SRC_BENCH.read_text(encoding="utf-8")
        if args.check:
            if not DST_BENCH.exists() or DST_BENCH.read_text(encoding="utf-8") != src_text:
                print(f"ERROR: {DST_BENCH} is out of sync with {SRC_BENCH}", file=sys.stderr)
                return 1
        else:
            DST_BENCH.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SRC_BENCH, DST_BENCH)

    hits = scan_banned_labels()
    if hits:
        print("ERROR: Prohibited design-system branding labels found:", file=sys.stderr)
        for rel, line_no, snippet in hits:
            print(f"  {rel}:{line_no}: {snippet}", file=sys.stderr)
        return 1

    print(f"Synced {SRC_BENCH.relative_to(ROOT)} -> {DST_BENCH.relative_to(ROOT)}; zero prohibited branding labels found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
