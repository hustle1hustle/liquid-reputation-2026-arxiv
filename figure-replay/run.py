"""Redraw seven figures and optionally check every RGB pixel at 144 dpi."""
import argparse
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
FIGURES = ("b2_breakeven", "b2_profit_surfaces", "b3_headstart", "b3_discovery",
           "fig_toy", "s9_kdistinct", "q3_redesign")


def render(pdf):
    from PIL import Image
    info = subprocess.check_output(["pdfinfo", pdf]).splitlines()
    if [line.split()[1] for line in info if line.startswith(b"Pages:")] != [b"1"]:
        raise ValueError(f"{pdf.name} must have one page")
    ppm = subprocess.check_output(["pdftoppm", "-r", "144", pdf])
    with Image.open(BytesIO(ppm)) as image:
        return image.convert("RGB")


def compare(reference, actual):
    from PIL import ImageChops
    ref, got = render(reference), render(actual)
    if ref.size != got.size:
        print(f"{actual.name}: dimensions differ {ref.size} vs {got.size}")
        return False
    red, green, blue = ImageChops.difference(ref, got).split()
    peak = ImageChops.lighter(red, ImageChops.lighter(green, blue))
    changed = ref.width * ref.height - peak.histogram()[0]
    print(f"{actual.name}: {ref.width}x{ref.height} changed={changed}")
    return changed == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", nargs="?", type=Path, help="paper-short/figures directory")
    args = parser.parse_args()
    output = Path.cwd() / "generated"
    if output.is_symlink():
        parser.error("generated must be a local directory")
    if args.reference:
        ref = args.reference.resolve()
        if ref == output or ref.is_relative_to(output):
            parser.error("keep references outside generated/")
        for name in FIGURES:
            if not (ref / f"{name}.pdf").is_file():
                parser.error(f"missing reference {name}.pdf")
    cache = Path.cwd() / ".cache"
    cache.mkdir(exist_ok=True)
    env = dict(os.environ, MPLCONFIGDIR=str(cache / "mpl"), XDG_CACHE_HOME=str(cache),
               TMPDIR=str(cache))
    with TemporaryDirectory(dir=cache) as tmp:
        folder = Path(tmp)
        for group in ("b2", "b3", "toy", "q3"):
            subprocess.run([sys.executable, "-B", ROOT / f"plot_{group}.py"],
                           cwd=folder, env=env, check=True)
        files = [folder / f"{name}.pdf" for name in FIGURES]
        if args.reference:
            matches = sum(compare(ref / pdf.name, pdf) for pdf in files)
            print(f"144 dpi RGB matches: {matches}/{len(files)}")
            if matches != len(files):
                return 1
        output.mkdir(exist_ok=True)
        for pdf in files:
            pdf.replace(output / pdf.name)
        print(f"Wrote {len(files)} PDFs to generated/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
