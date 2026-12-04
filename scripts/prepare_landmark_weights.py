"""Verify BZip2 completeness, extract the predictor, and test dlib deserialization."""
import argparse
import bz2
import hashlib
import json
from pathlib import Path

import dlib

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    destination = ROOT / "models/landmarks/shape_predictor_68_face_landmarks.dat"
    destination.parent.mkdir(parents=True, exist_ok=True)
    archive = args.archive.read_bytes()
    decoder = bz2.BZ2Decompressor()
    raw = decoder.decompress(archive)
    if not decoder.eof or decoder.unused_data:
        raise ValueError("Expected one intact BZip2 stream without trailing bytes")
    pending = destination.with_suffix(".partial")
    pending.write_bytes(raw)
    dlib.shape_predictor(str(pending))
    pending.replace(destination)
    metadata = {
        "source": args.source, "archive": str(args.archive.resolve()),
        "archive_bytes": len(archive), "archive_sha256": hashlib.sha256(archive).hexdigest(),
        "weights": str(destination), "weights_bytes": len(raw),
        "weights_sha256": hashlib.sha256(raw).hexdigest(), "dlib_version": dlib.__version__,
        "bzip2_complete": True, "predictor_loaded": True,
    }
    report = json.dumps(metadata, indent=2)
    (destination.parent / "integrity.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
