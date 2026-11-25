"""Test-wide settings."""

import os
import signal
import sys

import pytest

# Report lines over 74 columns raise in tests (a real run folds them instead: report.py).
os.environ.setdefault("TINYTOOLS_STRICT_WIDTH", "1")


@pytest.fixture(autouse=True)
def _no_watchdog_outlives_its_test(request):
    """The Lambda runner's flow tests start the instance's self-termination watchdog
    (selfterm.py) as a local process. On a real instance it dies with the instance; here
    it exits once the fake API shows the instance ended, but a fake that has shut down
    can't say so, so every watchdog a test started is killed when the test ends."""
    tmp = request.getfixturevalue("tmp_path") if "tmp_path" in request.fixturenames else None
    yield
    fake = sys.modules.get("fake_lambda")
    if fake is None:
        return
    while fake.WATCHDOGS:
        p = fake.WATCHDOGS.pop()
        if p.poll() is None:
            p.kill()
            p.wait()
    if tmp is not None:  # watchdogs started through the fake ssh, or in a driver process
        for armed in tmp.rglob(f"{fake.SELF_DIR}/armed"):
            text = armed.read_text()
            parts = text.split()
            # "armed <pid>", or "failed: key refused (HTTP N), pid <pid>" (still running)
            if len(parts) >= 2 and parts[0] == "armed" and parts[1].isdigit():
                pid = int(parts[1])
            elif text.startswith("failed: key refused") and parts[-1].isdigit():
                pid = int(parts[-1])
            else:
                continue
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
