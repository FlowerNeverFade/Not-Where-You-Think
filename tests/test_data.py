"""The data package tools: manifest, fetch from a folder, from one .zip file or over HTTP, verify."""
import collections
import http.server
import json
import os
import threading
import types
import urllib.request
import zipfile

import pytest

from nwyt import data


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A small package folder and a manifest of it in place of the repository's."""
    src = tmp_path / "package"
    (src / "breaking").mkdir(parents=True)
    (src / "realrobot" / "videos" / "task").mkdir(parents=True)
    (src / "README.md").write_bytes(b"package\n")
    (src / "breaking" / "rows.csv").write_bytes(b"a,b\n1,2\n")
    (src / "realrobot" / "videos" / "task" / "clip.mp4").write_bytes(bytes(range(256)) * 4)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(data.build_manifest(str(src))), encoding="utf-8")
    monkeypatch.setattr(data, "MANIFEST", str(manifest))
    return src


@pytest.fixture
def server(package, tmp_path, monkeypatch):
    """The folder above `package` behind a local HTTP server whose answers can be made to fail.

    `faults[path]` lists what goes wrong with the next requests of `path`, one entry per request; when the list is
    used up the file is served.  An entry is an HTTP status, or
        "drop"    the connection closes without an answer
        "cut"     the full length is announced, half of the file is sent, the connection closes
        "silent"  no answer comes
        "stall"   half of the file is sent, then nothing more
    `requests[path]` counts the requests.  `pauses` lists the waits between the attempts: they are recorded, not
    waited."""
    faults, requests, pauses = {}, collections.Counter(), []
    over = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.lstrip("/")
            requests[path] += 1
            fault = faults[path].pop(0) if faults.get(path) else None
            full = os.path.join(str(tmp_path), path)
            if fault == "drop":
                return
            if fault == "silent":
                over.wait(60)
                return
            if isinstance(fault, int) or not os.path.isfile(full):
                self.send_error(fault or 404)
                return
            with open(full, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body if fault is None else body[:len(body) // 2])
            if fault == "stall":
                over.wait(60)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    # no proxy between the test and its server
    monkeypatch.setattr(urllib.request, "urlopen", urllib.request.build_opener(urllib.request.ProxyHandler({})).open)
    monkeypatch.setattr(data, "time", types.SimpleNamespace(sleep=pauses.append))
    yield types.SimpleNamespace(url="http://127.0.0.1:%d" % httpd.server_address[1], faults=faults,
                                requests=requests, pauses=pauses)
    over.set()
    httpd.shutdown()
    httpd.server_close()


def _parts(folder):
    """Names of the half-written files below `folder`."""
    return [name for _, _, names in os.walk(str(folder)) for name in names if name.endswith(".part")]


def test_manifest_lists_every_file(package):
    files = data.manifest()["files"]
    assert [f["path"] for f in files] == ["README.md", "breaking/rows.csv", "realrobot/videos/task/clip.mp4"]
    assert data.manifest()["total_bytes"] == 8 + 8 + 1024
    assert data.verify(str(package)) == []


def test_fetch_from_a_folder_and_only_some_parts(package, tmp_path):
    dest = tmp_path / "copy"
    data.fetch(str(dest), str(package), only="breaking")
    assert sorted(os.listdir(dest)) == ["breaking"]
    assert data.verify(str(dest), only="breaking") == []
    assert ("README.md", "missing") in data.verify(str(dest))
    data.fetch(str(dest), str(package))
    assert data.verify(str(dest)) == []


@pytest.mark.parametrize("top", ["", "nwyt_data/"])
def test_fetch_from_one_zip_file(package, tmp_path, top):
    archive = tmp_path / "package.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for f in data.manifest()["files"]:
            z.write(os.path.join(str(package), f["path"]), top + f["path"])
    dest = tmp_path / "copy"
    data.fetch(str(dest), str(archive))
    assert data.verify(str(dest)) == []
    assert not [n for n in os.listdir(dest) if n.endswith(".part")]


def test_a_changed_file_is_reported_and_replaced(package, tmp_path):
    dest = tmp_path / "copy"
    data.fetch(str(dest), str(package))
    (dest / "breaking" / "rows.csv").write_bytes(b"a,b\n1,3\n")
    assert data.verify(str(dest)) == [("breaking/rows.csv", "differs from the manifest")]
    data.fetch(str(dest), str(package))
    assert data.verify(str(dest)) == []


def test_a_wrong_source_file_is_refused(package, tmp_path):
    (package / "breaking" / "rows.csv").write_bytes(b"a,b\n9,9\n")
    with pytest.raises(SystemExit):
        data.fetch(str(tmp_path / "copy"), str(package))
    assert not os.path.exists(tmp_path / "copy" / "breaking" / "rows.csv")
    assert not _parts(tmp_path / "copy")


def test_no_address_yet():
    with pytest.raises(SystemExit):
        data.fetch("unused", "<DATA_URL>")


def test_fetch_over_http(server, tmp_path):
    dest = tmp_path / "copy"
    data.fetch(str(dest), server.url + "/package/")
    assert data.verify(str(dest)) == []
    assert sorted(server.requests.values()) == [1, 1, 1] and server.pauses == []


@pytest.mark.parametrize("faults", [[503, 500, 429, 408], ["drop", "cut"], ["silent"], ["stall"]])
def test_a_download_that_fails_is_tried_again(server, tmp_path, monkeypatch, faults):
    monkeypatch.setattr(data, "TIMEOUT", 1)   # "silent" and "stall" end after this many seconds
    server.faults["package/breaking/rows.csv"] = list(faults)
    dest = tmp_path / "copy"
    data.fetch(str(dest), server.url + "/package")
    assert data.verify(str(dest)) == []
    assert server.requests["package/breaking/rows.csv"] == len(faults) + 1
    assert server.pauses == [data.BACKOFF * 2 ** n for n in range(len(faults))]
    assert not _parts(dest)


@pytest.mark.parametrize("fault", [503, "cut"])
def test_a_download_that_keeps_failing_ends_with_one_line(server, tmp_path, fault):
    server.faults["package/breaking/rows.csv"] = [fault] * 99
    dest = tmp_path / "copy"
    with pytest.raises(SystemExit) as stop:
        data.fetch(str(dest), server.url + "/package")
    message = str(stop.value)
    assert "breaking/rows.csv" in message and "run the same command again" in message and "\n" not in message
    assert server.requests["package/breaking/rows.csv"] == data.ATTEMPTS
    assert len(server.pauses) == data.ATTEMPTS - 1
    # the file before it is kept, the failed one left nothing, the one after it was not reached
    assert data.verify(str(dest)) == [("breaking/rows.csv", "missing"), ("realrobot/videos/task/clip.mp4", "missing")]
    assert not _parts(dest)
    # the same command again, once the server answers: only the missing files are downloaded
    server.faults.clear()
    data.fetch(str(dest), server.url + "/package")
    assert data.verify(str(dest)) == []
    assert server.requests["package/README.md"] == 1


def test_a_file_that_is_not_at_the_address_is_not_tried_again(server, package, tmp_path):
    (package / "breaking" / "rows.csv").unlink()
    with pytest.raises(SystemExit) as stop:
        data.fetch(str(tmp_path / "copy"), server.url + "/package")
    assert "HTTP 404" in str(stop.value) and "again" not in str(stop.value)
    assert server.requests["package/breaking/rows.csv"] == 1 and server.pauses == []
    assert not _parts(tmp_path / "copy")


def test_an_interrupt_leaves_no_half_written_file(server, tmp_path, monkeypatch):
    def interrupt(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(data, "time", types.SimpleNamespace(sleep=interrupt))
    server.faults["package/breaking/rows.csv"] = ["cut"]
    with pytest.raises(KeyboardInterrupt):
        data.fetch(str(tmp_path / "copy"), server.url + "/package")
    assert data.verify(str(tmp_path / "copy"), only="breaking") == [("breaking/rows.csv", "missing")]
    assert not _parts(tmp_path / "copy")


def test_the_archive_over_http(server, package, tmp_path):
    with zipfile.ZipFile(tmp_path / "package.zip", "w") as z:
        for f in data.manifest()["files"]:
            z.write(os.path.join(str(package), f["path"]), f["path"])
    server.faults["package.zip"] = ["cut", 503]
    dest = tmp_path / "copy"
    data.fetch(str(dest), server.url + "/package.zip")
    assert data.verify(str(dest)) == []
    assert server.requests["package.zip"] == 3 and not _parts(dest)
    # an archive that never arrives whole: one line, and nothing of it stays in the folder
    server.faults["package.zip"] = ["cut"] * 99
    again = tmp_path / "again"
    with pytest.raises(SystemExit) as stop:
        data.fetch(str(again), server.url + "/package.zip")
    assert "run the same command again" in str(stop.value) and "\n" not in str(stop.value)
    assert os.listdir(again) == []
