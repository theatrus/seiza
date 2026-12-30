"""Plan or prefetch survey references for one or more narrowband images.

By default, list URLs without fetching images. MDW and SHASSA need field
indexes, which Seiza caches on first use. --offline forbids all network access.
--download fetches missing images. Columbia or Swarthmore receives field IDs and CDS receives
the requested sky position and extent. No target image is sent.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex

import seiza


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path, help="linear narrowband FITS or XISF")
    parser.add_argument(
        "--survey", required=True, choices=["mdw", "shassa", "nsns-halpha", "nsns-oiii", "nsns-sii"]
    )
    parser.add_argument("--catalog-dir", type=Path, help="local star catalog if unsolved")
    parser.add_argument("--cache-dir", type=Path, help="directory for original survey files")
    parser.add_argument("--index", type=Path, help="optional local MDW_DR1_web_v2.1.csv")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--download", action="store_true", help="cache and validate the images")
    parser.add_argument("--max-fields", type=int, default=16)
    args = parser.parse_args()
    if args.survey == "shassa":
        print("SHASSA scientific and educational use requires credit. Commercial use requires permission.")
    elif args.survey.startswith("nsns-"):
        print("NSNS is CC BY-NC-SA 4.0.")
    for image in args.images:
        header = seiza.read_image_header(image)["headers"]
        wcs = seiza.Wcs.from_header(header)
        if wcs is None:
            if args.catalog_dir is None:
                parser.error(f"provide --catalog-dir to solve {image}")
            wcs = seiza.solve_image(image, catalog_dir=args.catalog_dir, sip_order=3).wcs
        try:
            fields = seiza.survey_references(
                args.survey, wcs, header["NAXIS1"], header["NAXIS2"],
                cache_dir=args.cache_dir, mdw_index=args.index, offline=args.offline,
                plan_only=not args.download, max_fields=args.max_fields,
            )
        except (OSError, ValueError, seiza.EngineError) as error:
            parser.error(str(error))
        print(image)
        print(fields[0]["credit"], fields[0]["terms"])
        options = ["--reproject-reference"]
        if args.catalog_dir:
            options.extend(["--solve-with", str(args.catalog_dir)])
        for field in fields:
            print(field["field"], field["url"])
            if args.download:
                print(field["sha256"], field["path"])
                options.extend(["--reference", field["path"]])
        if args.download:
            print(shlex.join(options))


if __name__ == "__main__":
    main()
