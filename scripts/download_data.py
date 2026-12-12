"""Download and extract the Penn-Fudan pedestrian dataset into data/."""

import argparse
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data", help="output directory")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "PennFudanPed" / "Annotation").exists():
        print(f"Dataset already present in {out / 'PennFudanPed'}")
        return
    archive = out / "PennFudanPed.zip"
    print(f"Downloading {URL} ...")
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out)
    archive.unlink()
    print(f"Done: {out / 'PennFudanPed'}")


if __name__ == "__main__":
    main()
