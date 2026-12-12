import pytest

from neurovision.pipeline import download_retfound_checkpoint as mod
from neurovision.pipeline.download_retfound_checkpoint import DownloadError, download_checkpoint


class _FakeResponse:
    def __init__(self, status_code=200, chunks=(b"abc", b"def")):
        self.status_code = status_code
        self._chunks = chunks

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size):
        yield from self._chunks


def test_download_checkpoint_raises_without_token(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(DownloadError, match="HF_TOKEN"):
        download_checkpoint(dest_dir=tmp_path, token=None)


def test_download_checkpoint_raises_on_401(tmp_path, monkeypatch):
    monkeypatch.setattr(mod.requests, "get", lambda *a, **k: _FakeResponse(status_code=401))
    with pytest.raises(DownloadError, match="401 Unauthorized"):
        download_checkpoint(dest_dir=tmp_path, token="fake-token")


def test_download_checkpoint_streams_real_content_to_dest_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(mod.requests, "get", lambda *a, **k: _FakeResponse(status_code=200, chunks=(b"hello ", b"world")))
    path = download_checkpoint(dest_dir=tmp_path, token="fake-token")

    assert path == tmp_path / "RETFound_mae_natureOCT.pth"
    assert path.read_bytes() == b"hello world"


def test_download_checkpoint_passes_bearer_token_in_header(tmp_path, monkeypatch):
    captured = {}

    def fake_get(url, headers=None, stream=None, timeout=None):
        captured["headers"] = headers
        return _FakeResponse()

    monkeypatch.setattr(mod.requests, "get", fake_get)
    download_checkpoint(dest_dir=tmp_path, token="my-secret-token")
    assert captured["headers"]["Authorization"] == "Bearer my-secret-token"
