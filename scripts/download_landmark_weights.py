"""Download the authorized dlib predictor from its official host."""
import concurrent.futures
import hashlib
from pathlib import Path
import time
from urllib.request import Request, urlopen

URL = "https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
TOTAL = 64040097
CHUNK = 1024 * 1024
EXPECTED = "7d6637b8f34ddb0c1363e09a4628acb34314019ec3566fd66b80c04dda6980f5"
DIRECTORY = Path("tmp/landmarks")


def download(start):
    stop = min(start + CHUNK, TOTAL) - 1
    path = DIRECTORY / f"part_{start:08}.bin"
    if path.exists() and path.stat().st_size == stop - start + 1:
        return path
    for attempt in range(4):
        try:
            request = Request(URL, headers={"Range": f"bytes={start}-{stop}"})
            with urlopen(request, timeout=45) as response:
                content_range = response.headers["Content-Range"]
                if response.status != 206 or content_range != f"bytes {start}-{stop}/{TOTAL}":
                    raise ValueError(f"Unexpected HTTP range: {response.status} {content_range}")
                data = response.read()
            if len(data) != stop - start + 1:
                raise ValueError(f"Short range {start}: {len(data)} bytes")
            path.write_bytes(data)
            print(f"Saved bytes {start}-{stop}", flush=True)
            return path
        except (OSError, ValueError) as error:
            print(f"Range {start}, attempt {attempt + 1}: {error}", flush=True)
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


def main():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
        parts = list(executor.map(download, range(0, TOTAL, CHUNK)))
    destination = DIRECTORY / "shape_predictor_68_face_landmarks.dat.bz2"
    pending = destination.with_suffix(".assembling")
    sha = hashlib.sha256()
    with pending.open("wb") as stream:
        for part in parts:
            data = part.read_bytes()
            sha.update(data)
            stream.write(data)
    if sha.hexdigest() != EXPECTED:
        raise ValueError(f"Compressed SHA-256 mismatch: {sha.hexdigest()}")
    pending.replace(destination)
    print(f"SHA-256 {sha.hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
