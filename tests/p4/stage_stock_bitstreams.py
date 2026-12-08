"""Stage the encoded bytes and expected decoded hashes from one stock P4 guest log."""
import base64
import hashlib
import re
import sys
from pathlib import Path


def stage(log, destination):
    lines = log.read_bytes().splitlines()
    modes = [line for line in lines if line.startswith(b"P4_MODE=")]
    if len(modes) != 1 or not modes[0].startswith(b"P4_MODE=stock "):
        raise ValueError("expected one stock guest run")
    for marker in (b"P4_ACCEPTANCE_PASS", b"P4_TEARDOWN_EXIT=0", b"P4_GUEST_EXIT=0"):
        if lines.count(marker) != 1:
            raise ValueError(f"missing or ambiguous stock result {marker!r}")
    destination.mkdir(parents=True, exist_ok=True)
    for codec in ("h264", "hevc"):
        start = f"P4_BITSTREAM_BEGIN {codec}".encode()
        end = f"P4_BITSTREAM_END {codec}".encode()
        if lines.count(start) != 1 or lines.count(end) != 1:
            raise ValueError(f"missing or ambiguous {codec} bitstream")
        encoded = b"".join(lines[lines.index(start) + 1:lines.index(end)])
        stream = base64.b64decode(encoded, validate=True)
        for suffix in ("annexb", "nv12"):
            name = f"{codec}.{suffix}"
            pattern = rb"([0-9a-f]{64})  /tmp/" + re.escape(name.encode())
            hashes = [match[1] for line in lines if (match := re.fullmatch(pattern, line))]
            if len(hashes) != 1:
                raise ValueError(f"expected one stock digest for {name}")
            if suffix == "annexb":
                if not stream or hashlib.sha256(stream).hexdigest().encode() != hashes[0]:
                    raise ValueError(f"stock bitstream digest mismatch for {name}")
                (destination / name).write_bytes(stream)
            else:
                expected = hashes[0] + b"  /tmp/" + name.encode() + b"\n"
                (destination / f"{codec}.sha256").write_bytes(expected)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
