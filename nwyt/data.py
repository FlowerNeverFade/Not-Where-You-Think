"""The data package: result files too big for the repository (one row per branch, rollout or query).

    python -m nwyt data fetch  [--dir data] [--from URL, folder or .zip] [--only breaking,fixing]
    python -m nwyt data verify [--dir data]
    python -m nwyt data list

The repository lists every file of the package with its size and SHA-256 hash in results/data_manifest.json.
`fetch` downloads the files from the address `data` of configs/links.toml (or --from) and checks each hash;
`verify` checks a folder that is already there.  The address is a URL or a folder that holds the files under their
paths, or one .zip file of the package (a URL or a local file).  Code that needs the package looks in --data, then in
$NWYT_DATA, then in ./data.

A download waits at most TIMEOUT seconds for the connection and for each read, and a download that fails is tried
again, ATTEMPTS times in all.  Complete files are kept, so after an interruption the same command downloads only the
files that are missing.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shutil
import socket
import sys
import time
import urllib.error
import urllib.request

from . import config

MANIFEST = os.path.join(config.REPO, "results", "data_manifest.json")
TIMEOUT = 30    # seconds a download waits for the connection, and for each read of the answer
ATTEMPTS = 7    # downloads of one file before fetch gives up
BACKOFF = 1.0   # seconds before the second attempt; twice as long before each further one


def manifest():
    with open(MANIFEST, encoding="utf-8") as f:
        return json.load(f)


def data_dir(path=None):
    """The folder of the data package: `path`, else $NWYT_DATA, else ./data."""
    return path or os.environ.get("NWYT_DATA") or "data"


def require(name, path=None):
    """Full path of one file of the package, or an error that says how to get it."""
    full = os.path.join(data_dir(path), name)
    if not os.path.exists(full):
        raise FileNotFoundError("%s is part of the data package and is not in %r: run `python -m nwyt data fetch`, "
                                "or point --data / NWYT_DATA at the package" % (name, data_dir(path)))
    return full


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_manifest(folder):
    """List the files of a data package folder (maintainers: `python -m nwyt data manifest <folder>`)."""
    out = []
    for root, _, names in sorted(os.walk(folder)):
        for name in sorted(names):
            full = os.path.join(root, name)
            rel = os.path.relpath(full, folder).replace(os.sep, "/")
            if rel == "MANIFEST.json":
                continue
            out.append({"path": rel, "bytes": os.path.getsize(full), "sha256": sha256(full)})
    return {"files": out, "total_bytes": sum(f["bytes"] for f in out)}


def _wanted(files, only):
    groups = [g for g in (only or "").split(",") if g]
    return [f for f in files if not groups or f["path"].split("/")[0] in groups]


def verify(folder, only=""):
    bad = []
    for f in _wanted(manifest()["files"], only):
        full = os.path.join(folder, f["path"])
        if not os.path.exists(full):
            bad.append((f["path"], "missing"))
        elif os.path.getsize(full) != f["bytes"] or sha256(full) != f["sha256"]:
            bad.append((f["path"], "differs from the manifest"))
    return bad


def _zip_member(names, path):
    """Name of `path` inside a .zip of the package: at the top, or below one top-level folder."""
    for name in names:
        if name == path or (name.endswith("/" + path) and name.count("/") == path.count("/") + 1):
            return name
    raise SystemExit("%s is not in the archive" % path)


class _Retry(Exception):
    """A download attempt failed in a way that the next attempt may not."""


def _reason(error):
    """A network error in a few words."""
    if isinstance(error, urllib.error.URLError):
        error = error.reason
    if isinstance(error, (TimeoutError, socket.timeout)):
        return "no answer within %g s" % TIMEOUT
    return str(error) or type(error).__name__


def _attempt(url, tmp, size):
    """One download of `url` into the file `tmp`.  `size`: the length of the file in bytes, None if it is not known.
    Raises _Retry after a failure of the connection or of the server, and ends the command after an answer that
    another attempt would not change (not found, not allowed)."""
    network = (OSError, http.client.HTTPException)
    try:
        answer = urllib.request.urlopen(url, timeout=TIMEOUT)
    except urllib.error.HTTPError as e:
        e.close()
        if e.code in (408, 425, 429) or e.code >= 500:
            raise _Retry("HTTP %d (%s)" % (e.code, e.reason))
        raise SystemExit("%s: HTTP %d (%s).  Check the address of the data package (configs/links.toml: data, "
                         "or --from)." % (url, e.code, e.reason))
    except network as e:
        raise _Retry(_reason(e))
    got = 0
    with answer, open(tmp, "wb") as out:
        try:
            expected = int(answer.headers.get("Content-Length", ""))
        except ValueError:
            expected = size
        while True:
            try:
                block = answer.read(1 << 16)
            except network as e:
                raise _Retry(_reason(e))
            if not block:
                break
            out.write(block)
            got += len(block)
    if expected is not None and got < expected:   # a connection that closes early can end the reads without an error
        raise _Retry("the connection closed after %d of %d bytes" % (got, expected))


def _download(url, tmp, size, what, again):
    """`url` into the file `tmp`, in up to ATTEMPTS attempts with a pause before each new one that doubles from
    BACKOFF seconds.  If none succeeds the command ends with one line: that `what` could not be downloaded, the last
    reason, and `again` (what running the command once more does)."""
    pause = BACKOFF
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return _attempt(url, tmp, size)
        except _Retry as e:
            reason = str(e)
        if attempt < ATTEMPTS:
            print("   %s; attempt %d of %d in %g s" % (reason, attempt + 1, ATTEMPTS, pause), flush=True)
            time.sleep(pause)
            pause *= 2
    raise SystemExit("%s: the download failed %d times (last: %s).  %s" % (what, ATTEMPTS, reason, again))


def fetch(folder, source, only=""):
    files = _wanted(manifest()["files"], only)
    if not source or source.startswith("<"):
        raise SystemExit("the data package has no public address yet (configs/links.toml: data).  "
                         "Pass --from <URL, folder or .zip file> if you have a copy.")
    todo = []
    for f in files:
        dest = os.path.join(folder, f["path"])
        if not (os.path.exists(dest) and os.path.getsize(dest) == f["bytes"] and sha256(dest) == f["sha256"]):
            todo.append(f)
    archive = downloaded = None
    try:
        if todo and source.lower().split("?")[0].endswith(".zip"):
            import zipfile
            if not os.path.isfile(source):
                os.makedirs(folder, exist_ok=True)
                downloaded = os.path.join(folder, "package.zip.part")
                print("downloading %s" % source, flush=True)
                _download(source, downloaded, None, source,
                          "Nothing of the archive is kept: run the same command again to download it from the start.")
            try:
                archive = zipfile.ZipFile(downloaded or source)
            except zipfile.BadZipFile:
                raise SystemExit("%s is not a complete .zip file" % source)
            names = archive.namelist()
        for n, f in enumerate(todo, 1):
            dest = os.path.join(folder, f["path"])
            os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
            print("[%d/%d] %s (%.1f MB)" % (n, len(todo), f["path"], f["bytes"] / 1e6), flush=True)
            tmp = dest + ".part"
            try:
                if archive is not None:
                    with archive.open(_zip_member(names, f["path"])) as r, open(tmp, "wb") as out:
                        shutil.copyfileobj(r, out)
                elif os.path.isdir(source):
                    shutil.copyfile(os.path.join(source, f["path"]), tmp)
                else:
                    _download(source.rstrip("/") + "/" + f["path"], tmp, f["bytes"], f["path"],
                              "Complete files are kept: run the same command again to download the rest.")
                if os.path.getsize(tmp) != f["bytes"] or sha256(tmp) != f["sha256"]:
                    raise SystemExit("%s: the downloaded file differs from the manifest" % f["path"])
            except BaseException:   # also an interrupt from the keyboard: no half-written file stays behind
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise
            os.replace(tmp, dest)
    finally:
        if archive is not None:
            archive.close()
        if downloaded and os.path.exists(downloaded):
            os.remove(downloaded)
    print("%d files in %s" % (len(files), folder))


def cli(argv=None):
    ap = argparse.ArgumentParser(prog="nwyt data", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fetch", help="download the package and check it")
    a.add_argument("--dir", default=None)
    a.add_argument("--from", dest="source", default=None,
                   help="URL or folder with the files, or one .zip of the package (default: configs/links.toml)")
    a.add_argument("--only", default="", help="top-level folders, e.g. breaking,fixing")
    b = sub.add_parser("verify", help="check a folder against the manifest")
    b.add_argument("--dir", default=None)
    b.add_argument("--only", default="")
    sub.add_parser("list", help="list the files of the package")
    c = sub.add_parser("manifest", help="(maintainers) write results/data_manifest.json from a package folder")
    c.add_argument("folder")
    args = ap.parse_args(argv)
    if args.cmd == "list":
        m = manifest()
        for f in m["files"]:
            print("%10.1f MB  %s" % (f["bytes"] / 1e6, f["path"]))
        print("%10.1f MB  in %d files" % (m["total_bytes"] / 1e6, len(m["files"])))
        return 0
    if args.cmd == "manifest":
        m = build_manifest(args.folder)
        for path in (MANIFEST, os.path.join(args.folder, "MANIFEST.json")):
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(m, f, indent=2)
                f.write("\n")
        print("%d files, %.1f MB" % (len(m["files"]), m["total_bytes"] / 1e6))
        return 0
    folder = data_dir(args.dir)
    if args.cmd == "fetch":
        fetch(folder, args.source or config.links().get("data", ""), args.only)
    bad = verify(folder, args.only)
    for path, why in bad:
        print("%s: %s" % (path, why))
    print("the package in %s is complete" % folder if not bad else "%d file(s) missing or different" % len(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(cli())
