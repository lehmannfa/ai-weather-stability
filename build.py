"""
Build the plot viewer: copy the diagnostic plots of the three metrics into
gh_pages/plots/ and write gh_pages/manifest.js, the list of available
(model, variable, initial time) combinations read by index.html.

Usage (from anywhere):
    python gh_pages/build.py            # copy the plots and write the manifest
    python gh_pages/build.py --no_copy  # only rewrite the manifest

Plots are expected in plots/<metric>/<metric>_<model>_<variable>_<initial_time>.png
(written by the metric scripts with --save_plot).
"""
import argparse
import json
import re
import shutil
from pathlib import Path

PAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PAGE_DIR.parent
METRICS = ["blowup", "seasonality", "smallscale"]
PATTERN = re.compile(r"^(?P<metric>[a-z]+)_(?P<model>[^_]+)_(?P<var>[^_]+)_(?P<init>\d{4}-\d{2}-\d{2})\.png$")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no_copy", action="store_true", help="Do not copy the plots, only write the manifest.")
    args = parser.parse_args()

    entries = {}   # (model, var, init) -> list of metrics with a plot
    for metric in METRICS:
        src_dir = REPO_DIR / "plots" / metric
        dst_dir = PAGE_DIR / "plots" / metric
        if not args.no_copy:
            dst_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(src_dir.glob(f"{metric}_*.png")):
            m = PATTERN.match(src.name)
            if m is None or m["metric"] != metric:
                print(f"skipped (unexpected name): {src}")
                continue
            if not args.no_copy:
                shutil.copy2(src, dst_dir / src.name)
            entries.setdefault((m["model"], m["var"], m["init"]), []).append(metric)

    rows = [[model, var, init, metrics] for (model, var, init), metrics in sorted(entries.items())]
    (PAGE_DIR / "manifest.js").write_text(
        "// Written by build.py: [model, variable, initial time, metrics with a plot]\n"
        "window.PLOTS = " + json.dumps(rows, separators=(",", ":")) + ";\n")
    n_full = sum(len(r[3]) == len(METRICS) for r in rows)
    print(f"{len(rows)} combinations ({n_full} with all {len(METRICS)} metrics) -> {PAGE_DIR / 'manifest.js'}")


if __name__ == "__main__":
    main()
