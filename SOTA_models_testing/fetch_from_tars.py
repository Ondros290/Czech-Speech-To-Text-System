"""Extract only the recordings you need from large AudioPSP .tar archives.

Input : needed_files.txt (from list_needed_files.py), one filePath per line
        one or more tar sources: download URLs or local paths
Output: the needed files under --out-root, using their filePath as the relative
        path, so --out-root can be passed directly as --audio-root.

Three modes, chosen per source (--mode auto):
  local   source is a file on disk: walk the tar and copy out only needed files
  range   URL, server supports HTTP Range, tar is NOT compressed: read only the
          512-byte tar headers plus the needed members (small download)
  stream  URL without Range support, or a .tar.gz: the whole archive is
          downloaded as a stream and unneeded data is discarded immediately.
          Needs almost no disk space but the full bandwidth, and stops early
          once every needed file has been found.

--dry-run (local and range modes) lists what would be extracted and how many
MB that is, without writing anything.

Examples:
  python fetch_from_tars.py --needed needed_files.txt --out-root data/AudioPSP \
      --dry-run  URL1 URL2 URL3
  python fetch_from_tars.py --needed needed_files.txt --out-root data/AudioPSP \
      URL1 URL2 URL3
"""
from __future__ import annotations

import argparse
import io
import posixpath
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path


def clean(p: str) -> str:
    p = str(p).replace("\\", "/")
    while p.startswith("./") or p.startswith("/"):
        p = p[2:] if p.startswith("./") else p[1:]
    return p


class Matcher:
    """Map tar member names to dataset filePaths (exact, path suffix, unique basename)."""

    def __init__(self, paths, strict=False):
        self.wanted = {clean(p).lower(): p for p in paths}
        self.by_base = {}
        for p in paths:
            self.by_base.setdefault(posixpath.basename(clean(p)).lower(), []).append(p)
        self.strict = strict

    def match(self, name):
        parts = clean(name).lower().split("/")
        for k in range(len(parts)):
            hit = self.wanted.get("/".join(parts[k:]))
            if hit:
                return hit
        if not self.strict:
            c = self.by_base.get(parts[-1], [])
            if len(c) == 1:
                return c[0]
        return None


class RangeFile(io.RawIOBase):
    """Read-only, seekable file object over HTTP Range requests."""

    def __init__(self, url, size, chunk=1 << 16):
        self.url, self.size, self.chunk = url, size, chunk
        self.pos, self.buf, self.buf_start = 0, b"", 0
        self.requests = self.bytes = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _fetch(self, start, n):
        end = min(start + n, self.size) - 1
        if end < start:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        self.requests += 1
        self.bytes += len(data)
        return data

    def read(self, n=-1):
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        if self.buf_start <= self.pos and self.pos + n <= self.buf_start + len(self.buf):
            o = self.pos - self.buf_start
            out = self.buf[o:o + n]
        elif n >= self.chunk:
            out = self._fetch(self.pos, n)
        else:
            self.buf, self.buf_start = self._fetch(self.pos, self.chunk), self.pos
            out = self.buf[:n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def probe(url):
    """Return (supports_range, total_size, first_two_bytes)."""
    req = urllib.request.Request(url, headers={"Range": "bytes=0-1"})
    with urllib.request.urlopen(req) as r:
        if r.status == 206:
            total = int(r.headers["Content-Range"].split("/")[-1])
            return True, total, r.read(2)
        return False, None, r.read(2)


def is_url(s):
    return s.startswith(("http://", "https://"))


def copy_member(tf, m, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    with tf.extractfile(m) as src, open(part, "wb") as out:
        shutil.copyfileobj(src, out, 8 << 20)
    part.rename(dst)


def process_tar(tf, matcher, remaining, out_root, dry, stats, seekable):
    for m in tf:
        if not remaining:
            break
        if not m.isfile():
            continue
        fp = matcher.match(m.name)
        if fp is None or fp not in remaining:
            continue
        remaining.discard(fp)
        stats["files"] += 1
        stats["bytes"] += m.size
        print(f"  {'would extract' if dry else 'extract'} {m.name} ({m.size / 1e6:.1f} MB) -> {fp}")
        if not dry:
            copy_member(tf, m, out_root / clean(fp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help="tar URLs or local paths")
    ap.add_argument("--needed", required=True, help="text file with one filePath per line")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--mode", choices=["auto", "range", "stream"], default="auto")
    ap.add_argument("--strict", action="store_true",
                    help="no basename fallback when matching tar members to filePaths")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    needed = [l.strip() for l in open(args.needed, encoding="utf-8") if l.strip()]
    remaining = set(needed)
    matcher = Matcher(needed, args.strict)
    out_root = Path(args.out_root)
    print(f"{len(needed)} recordings needed")

    for src in args.sources:
        if not remaining:
            break
        print(f"\n{src}")
        stats = {"files": 0, "bytes": 0}
        rf = None
        if not is_url(src):
            mode = "local"
            tf = tarfile.open(src, "r:*")
        else:
            ranged, size, magic = probe(src)
            gz = magic == b"\x1f\x8b"
            mode = args.mode
            if mode == "auto":
                mode = "range" if (ranged and not gz) else "stream"
            if mode == "range" and (not ranged or gz):
                print(f"  range mode impossible (range support: {ranged}, gzip: {gz}); using stream")
                mode = "stream"
            if mode == "range":
                rf = RangeFile(src, size)
                tf = tarfile.open(fileobj=rf, mode="r:")
            else:
                if args.dry_run:
                    print("  dry run is not possible in stream mode (needs a full download); skipping")
                    continue
                tf = tarfile.open(fileobj=urllib.request.urlopen(src), mode="r|*")
        print(f"  mode: {mode}")
        with tf:
            process_tar(tf, matcher, remaining, out_root, args.dry_run, stats, mode != "stream")
        msg = f"  {stats['files']} files, {stats['bytes'] / 1e6:.1f} MB of audio"
        if rf:
            msg += f"; HTTP: {rf.requests} requests, {rf.bytes / 1e6:.1f} MB transferred"
        print(msg)

    print(f"\nnot found in any source: {len(remaining)}")
    for fp in sorted(remaining)[:20]:
        print("  ", fp)
    sys.exit(1 if remaining else 0)


if __name__ == "__main__":
    main()
