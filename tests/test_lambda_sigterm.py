"""A SIGTERM (or SIGHUP) that lands inside a broad ``except Exception`` of the run phase
must still end the run as interrupted (T1 review 3).

``Interrupted`` used to subclass ``Exception``, so a signal arriving while the runner was
inside ``remote.poll`` (an ssh round trip with SSHRemote, so most of the loop's time) was
logged as "poll failed" and the run went on, billing until the deadline; the checkpoint
fetch had the same hole. Fake API and local processes only; nothing talks to Lambda."""

import os
import signal
import time

import pytest
import test_lambda_run as tl
from fake_lambda import FakeLambda, LocalRemote, timeout_shim

from tinytools import lambda_run as lr


@pytest.fixture(autouse=True)
def shim(tmp_path, monkeypatch):
    bin_dir = timeout_shim(tmp_path / "bin")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return bin_dir


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    tl._git(repo, "init", "-q")
    (repo / "README.md").write_text("demo repo\n")
    return repo


def test_the_signals_and_the_deadline_are_not_exceptions():
    """What the fix rests on: no ``except Exception`` can catch them."""
    for cls in (lr.Interrupted, lr.TimeLimit):
        assert issubclass(cls, BaseException) and not issubclass(cls, Exception)


class SignalDuringPoll(LocalRemote):
    """The signal arrives while poll() runs, once the job is under way."""

    sent = False

    def poll(self, offset):
        log = self.dir / ".run" / "log.txt"
        if not SignalDuringPoll.sent and log.exists() and "+ sleep" in log.read_text():
            SignalDuringPoll.sent = True
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.05)  # the handler runs here, inside poll()
        return super().poll(offset)


def test_sigterm_inside_poll_interrupts_the_run(repo, tmp_path):
    tl.write_exp(repo, ["sleep 4"])
    SignalDuringPoll.sent = False
    with FakeLambda(tl.KEY, boot_polls=2, term_polls=2) as fake:
        runner, out = tl.make_runner(repo, fake, tmp_path, remote_cls=SignalDuringPoll)
        assert runner.run() == lr.EXIT_FAILED
        assert fake.statuses() == ["terminated"]
    assert SignalDuringPoll.sent
    assert tl.run_json(repo)["status"] == "interrupted (SIGTERM)"
    assert "poll failed" not in out.getvalue()


class SignalDuringCheckpoint(LocalRemote):
    """The signal arrives inside a checkpoint fetch (the job asked for one)."""

    sent = False

    def fetch(self, *a, **k):
        if not SignalDuringCheckpoint.sent:
            SignalDuringCheckpoint.sent = True
            os.kill(os.getpid(), signal.SIGHUP)
            time.sleep(0.05)
        return super().fetch(*a, **k)


def test_sighup_inside_a_checkpoint_fetch_interrupts_the_run(repo, tmp_path):
    tl.write_exp(repo, [*tl.WRITES, "echo TINYTOOLS_FETCH_NOW", "sleep 4"])
    SignalDuringCheckpoint.sent = False
    with FakeLambda(tl.KEY, boot_polls=2, term_polls=2) as fake:
        runner, out = tl.make_runner(repo, fake, tmp_path, remote_cls=SignalDuringCheckpoint)
        assert runner.run() == lr.EXIT_FAILED
        assert fake.statuses() == ["terminated"]
    assert SignalDuringCheckpoint.sent
    assert tl.run_json(repo)["status"] == "interrupted (SIGHUP)"
    assert "checkpoint fetch failed" not in out.getvalue()


# -- a second signal before cleanup (T1b review 6) -------------------------------------


@pytest.mark.parametrize("sig, status", [(signal.SIGTERM, "interrupted (SIGTERM)"),
                                         (signal.SIGINT, "interrupted (Ctrl-C)")])
def test_a_second_signal_before_cleanup_still_terminates(repo, tmp_path, sig, status):
    """The first signal is handled; a second lands after the ``except`` clause ran but
    before ``_cleanup`` ignores signals. The handler ignored all three before it raised,
    so the second does nothing: cleanup runs, the instance is terminated, and the status
    and exit code are the first signal's (SIGINT still reads as Ctrl-C)."""
    tl.write_exp(repo, ["sleep 4"])

    class SignalDuringPollOnce(LocalRemote):
        sent = False

        def poll(self, offset):
            log = self.dir / ".run" / "log.txt"
            if not SignalDuringPollOnce.sent and log.exists() and "+ sleep" in log.read_text():
                SignalDuringPollOnce.sent = True
                os.kill(os.getpid(), sig)
                time.sleep(0.05)
            return super().poll(offset)

    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    try:
        with FakeLambda(tl.KEY, boot_polls=2, term_polls=2) as fake:
            runner, _ = tl.make_runner(repo, fake, tmp_path, remote_cls=SignalDuringPollOnce)
            original = runner._cleanup
            seen = {}

            def second_signal_then_cleanup(old):
                seen["handlers"] = {s: signal.getsignal(s) for s in saved}
                os.kill(os.getpid(), sig)  # lands before _cleanup's own SIG_IGN
                time.sleep(0.05)
                return original(old)

            runner._cleanup = second_signal_then_cleanup
            code = runner.run()
            after = {s: signal.getsignal(s) for s in saved}
            statuses = fake.statuses()
            if statuses != ["terminated"]:  # don't leave the fake's instance behind
                original({})
    finally:
        for s, h in saved.items():
            signal.signal(s, h)
    assert statuses == ["terminated"], statuses
    assert code == lr.EXIT_FAILED
    assert tl.run_json(repo)["status"] == status
    assert set(seen["handlers"].values()) == {signal.SIG_IGN}
    assert after == saved  # cleanup put back the handlers the run started with


def test_nothing_runs_between_installing_the_handlers_and_the_try():
    """T1c review N2: a statement after ``_handlers()`` and before the ``try`` is a
    window where a signal raises with nothing launched and leaves the signals ignored."""
    import inspect

    lines = [x.strip() for x in inspect.getsource(lr.Runner.run).splitlines()]
    i = next(i for i, x in enumerate(lines) if "self._handlers()" in x)
    assert lines[i + 1] == "try:"


@pytest.mark.parametrize("sig,status", [(signal.SIGTERM, "interrupted (SIGTERM)"),
                                        (signal.SIGINT, "interrupted (Ctrl-C)")])
@pytest.mark.parametrize("confirmed", [True, False])
def test_a_first_signal_inside_an_except_body_reaches_the_exit_code(repo, tmp_path, sig,
                                                                     status, confirmed):
    """T-SDb review F2: setup fails, and the first signal lands while ``except
    Exception`` formats its status. run() still cleans up and returns an exit code: the
    run's own, or EXIT 3 when termination isn't confirmed (the check after ``finally``
    is not skipped)."""
    tl.write_exp(repo, ["true"])

    class Boom(RuntimeError):
        def __str__(self):
            os.kill(os.getpid(), sig)
            time.sleep(0.05)  # the handler raises here, inside the except body
            return "setup broke"

    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    try:
        with FakeLambda(tl.KEY, boot_polls=2, term_polls=2) as fake:
            runner, out = tl.make_runner(repo, fake, tmp_path)

            def setup():
                raise Boom()
            runner._setup = setup
            if not confirmed:
                original = runner._cleanup

                def unconfirmed(old):
                    original(old)
                    return False
                runner._cleanup = unconfirmed
            code = runner.run()
            statuses = fake.statuses()
    finally:
        for s, h in saved.items():
            signal.signal(s, h)
    assert statuses == ["terminated"], statuses
    assert tl.run_json(repo)["status"] == status
    if confirmed:
        assert code == lr.EXIT_FAILED
    else:
        assert code == lr.EXIT_UNCONFIRMED
        assert "EXIT 3: termination is not confirmed" in out.getvalue()
