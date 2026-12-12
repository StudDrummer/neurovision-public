from neurovision.config import get_device


def test_get_device_explicit_override_wins():
    assert get_device("cuda") == "cuda"
    assert get_device("cpu") == "cpu"


def test_get_device_env_var_override(monkeypatch):
    monkeypatch.setenv("NEUROVISION_DEVICE", "cuda")
    assert get_device(None) == "cuda"


def test_get_device_falls_back_to_cpu_when_no_cuda_or_mps(monkeypatch):
    """Mocks the internal CUDA/MPS-check helpers directly rather than
    touching real torch.cuda/torch.backends.mps machinery - this makes the
    test fast and correct on ANY machine (GPU, Apple Silicon, or neither),
    instead of hardcoding an assumption about the test-running machine's
    hardware (an earlier version of this test did exactly that for CUDA,
    and failed - correctly - on a real GPU machine)."""
    monkeypatch.delenv("NEUROVISION_DEVICE", raising=False)
    monkeypatch.setattr("neurovision.config._cuda_available_with_timeout", lambda timeout_seconds=3.0: False)
    monkeypatch.setattr("neurovision.config._mps_available", lambda: False)
    assert get_device(None) == "cpu"


def test_get_device_auto_detects_cuda_when_available(monkeypatch):
    monkeypatch.delenv("NEUROVISION_DEVICE", raising=False)
    monkeypatch.setattr("neurovision.config._cuda_available_with_timeout", lambda timeout_seconds=3.0: True)
    monkeypatch.setattr("neurovision.config._mps_available", lambda: False)
    assert get_device(None) == "cuda"


def test_get_device_auto_detects_mps_when_cuda_unavailable(monkeypatch):
    monkeypatch.delenv("NEUROVISION_DEVICE", raising=False)
    monkeypatch.setattr("neurovision.config._cuda_available_with_timeout", lambda timeout_seconds=3.0: False)
    monkeypatch.setattr("neurovision.config._mps_available", lambda: True)
    assert get_device(None) == "mps"


def test_get_device_cuda_takes_priority_over_mps(monkeypatch):
    monkeypatch.delenv("NEUROVISION_DEVICE", raising=False)
    monkeypatch.setattr("neurovision.config._cuda_available_with_timeout", lambda timeout_seconds=3.0: True)
    monkeypatch.setattr("neurovision.config._mps_available", lambda: True)
    assert get_device(None) == "cuda"


def test_cuda_available_with_timeout_returns_false_on_hang(monkeypatch):
    """Regression test for the actual bug this was built to prevent:
    torch.cuda.is_available() hanging indefinitely must not hang this
    function past its timeout - confirmed by direct reproduction during
    development, not a hypothetical scenario."""
    import time

    from neurovision.config import _cuda_available_with_timeout

    def _hangs_forever():
        time.sleep(30)
        return True

    monkeypatch.setattr("torch.cuda.is_available", _hangs_forever)
    start = time.time()
    result = _cuda_available_with_timeout(timeout_seconds=1.0)
    elapsed = time.time() - start
    assert result is False
    assert elapsed < 2.0  # must return promptly, not wait for the full 30s
