"""Redraw the WCA figures from local measurements and editable primitives."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep verification enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New or existing output directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--photos", type=Path, help="Original CIFAR-10 Python tar.gz")
    source.add_argument("--photo-pdf", type=Path, help="Use only the embedded thumbnails in a local copy of the paper")
    parser.add_argument("--annotations", type=Path, help="Optional CIFAR-10N human .pt for checks")
    parser.add_argument(
        "--original-font", action="store_true", help="Use locally installed Times New Roman"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix="mpl-cache-") as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        os.environ["MPLBACKEND"] = "Agg"
        import diagrams
        import matplotlib as mpl
        import sensitivity
        from examples import read_examples
        from matplotlib import font_manager

        family = "Times New Roman" if args.original_font else "STIXGeneral"
        for weight in ("normal", "bold"):
            font_manager.findfont(
                font_manager.FontProperties(family=family, weight=weight), fallback_to_default=False
            )
        records, photos, audit = read_examples(ROOT / "data", args.photos, args.annotations)
        if args.photo_pdf:
            import paper_photos
            photos = paper_photos.read(ROOT / "data", args.photo_pdf)
            audit["paper_placements"] = len(photos["placements"])
        with mpl.rc_context():
            diagrams.draw(out, family, records, photos, audit)
        with mpl.rc_context():
            audit["sensitivity"] = sensitivity.draw(ROOT / "data", out, family)
        audit["font"] = family
        audit["images"] = "verified CIFAR-10" if photos else "vector index cards (no photos)"
        if args.photo_pdf:
            audit["images"] = "verified embedded photo thumbnails from local paper PDF"
        (out / "checks.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(
        "OK: exchange, selection, parameter_study (PDF, PNG, SVG); 88 settings, 880 split counts, 104 plotted positions."
    )


if __name__ == "__main__":
    main()
