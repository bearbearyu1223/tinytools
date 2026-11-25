"""The instance terminates itself (post 10's decision H8 (b); playbook rule 5).

``selfterm.py`` runs on the instance, independent of the job and of the laptop: it
terminates the instance at its deadline (launch + max_hours - a margin), a grace period
after the command list ends (success or failure), or if the commands never start. The
laptop's own termination is unchanged; these tests kill the laptop's side outright
(SIGKILL: no cleanup runs) and check that the instance still ends terminated.

Fake API (127.0.0.1) and local processes only; nothing talks to Lambda."""

import datetime as dt
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import test_lambda_run as tl
from fake_lambda import H100, FakeLambda, LocalRemote, fake_ssh, timeout_shim

from tinytools import lambda_run as lr
from tinytools import selfterm

KEY = tl.KEY
INSTANCE_KEY = "sk-test-INSTANCE-fedcba9876543210"
TERMINATE = ("POST", "/instance-operations/terminate")
SCRIPT = Path(selfterm.__file__)


@pytest.fixture(autouse=True)
def shim(tmp_path, monkeypatch):
    bin_dir = timeout_shim(tmp_path / "bin")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return bin_dir


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    tl._git(r, "init", "-q")
    (r / "README.md").write_text("demo repo\n")
    return r


def wait_for(cond, timeout: float, what: str) -> None:
    t0 = time.time()
    while not cond():
        assert time.time() - t0 < timeout, f"timed out waiting for {what}"
        time.sleep(0.05)


# -- the decision (pure) -----------------------------------------------------------------


def test_decide():
    d = selfterm.decide
    # (now, deadline, start_by, job, ended_at, grace)
    assert d(5, 10, 8, "running", None, 3) is None
    assert d(10, 10, 8, "running", None, 3) == "the deadline (max_hours) has passed"
    assert d(5, 10, 100, "ended", 4, 3) is None  # within the grace: the laptop's turn
    assert "command list ended" in d(7, 10, 100, "ended", 4, 3)
    assert d(5, 10, 8, "waiting", None, 3) is None
    assert d(8, 10, 8, "waiting", None, 3) == "the commands never started"
    assert d(9, 10, 8, "running", None, 3) is None  # start_by only counts before a start
    assert d(11, 10, 100, "ended", 10.5, 3).startswith("the deadline")
    # (..., beat_age, fresh): after the grace, a fresh laptop heartbeat defers the list's end
    assert d(7, 10, 100, "ended", 4, 3, 0.5, 2) is None
    assert "command list ended" in d(7, 10, 100, "ended", 4, 3, 2.0, 2)  # stale
    assert "command list ended" in d(7, 10, 100, "ended", 4, 3, None, 2)  # never seen
    assert d(10, 10, 100, "ended", 4, 3, 0.0, 2).startswith("the deadline")  # never deferred


def test_job_state(tmp_path):
    run = tmp_path / ".run"
    run.mkdir()
    assert selfterm.job_state(str(run)) == "waiting"
    (run / "pid").write_text(str(os.getpid()))
    assert selfterm.job_state(str(run)) == "running"
    p = subprocess.Popen(["true"])
    p.wait()
    (run / "pid").write_text(str(p.pid))  # gone, no exit code: it died
    assert selfterm.job_state(str(run)) == "ended"
    (run / "pid").write_text(str(os.getpid()))
    (run / "exit").write_text("3\n")  # a failing command
    assert selfterm.job_state(str(run)) == "ended"


def test_the_key_setting_the_args_and_the_deadline():
    env = {"LAMBDA_API_KEY": KEY}
    assert lr.instance_key(env) == ("LAMBDA_API_KEY", KEY)
    assert lr.instance_key({**env, lr.INSTANCE_KEY_ENV: INSTANCE_KEY}) == (
        lr.INSTANCE_KEY_ENV, INSTANCE_KEY)
    args = lr.watchdog_args(instance_id="i-1", api="https://x/api/v1", deadline_in=99.4,
                            start_within=2100, grace=600, tick=15, check=300, retry=30,
                            min_interval=1, rate_wait=1)
    assert KEY not in " ".join(args) and INSTANCE_KEY not in " ".join(args)
    assert args[args.index("--key-file") + 1] == f"{lr.SELF_DIR}/key"
    assert not args[args.index("--key-file") + 1].startswith(lr.REMOTE_DIR)  # fetch can't reach it
    assert selfterm.parse_args(args).deadline_in == 99
    # with the real reserve: after the laptop's last fetch, before the hard end
    hard = 10_000.0
    end = lr.self_end(hard, lr.RESERVE_S)
    assert hard - lr.TERMINATE_ALLOW_S < end < hard and end == hard - lr.SELF_MARGIN_S
    assert lr.SELF_GRACE_S > lr.FETCH_TIMEOUT_S + lr.STOP_WAIT_S + lr.POLL_S
    assert selfterm.parse_args(args).fresh == lr.SELF_FRESH_S


# -- the grace and the heartbeat window, summed from the timeouts (T-SD review R2) ----------


def test_the_grace_and_the_heartbeat_window_cover_the_laptops_timeouts():
    """Summed here from the constants the code uses (the next test checks it uses them),
    so a timeout raised later can't silently outgrow the grace or the window."""
    api = (lr.API_TIMEOUT_S
           + sum(min(lr.RATE_WAIT_MAX_S, lr.RATE_WAIT_S * 2 ** i) for i in range(lr.RATE_RETRIES))
           + (lr.RATE_RETRIES + 1) * lr.API_MIN_INTERVAL_S)
    assert lr.api_call_worst_s() == api == 82
    worst = (api + lr.SSH_CHECK_TIMEOUT_S          # the 5-minute checks: status, watchdog
             + lr.POLL_S + lr.POLL_TIMEOUT_S + lr.POLL_S  # sleep, a poll that times out, sleep
             + lr.POLL_TIMEOUT_S                   # the poll that sees .run/exit
             + lr.STOP_WAIT_S + lr.STOP_SSH_S      # stop (after a failure)
             + lr.FETCH_TIMEOUT_S                  # fetch
             + lr.SSH_CHECK_TIMEOUT_S              # remove_key
             + api)                                # the status read before terminate
    assert lr.laptop_worst_path_s() == worst == 844
    assert lr.SELF_GRACE_S > worst and lr.SELF_GRACE_S >= 15 * 60
    gap = max(lr.FETCH_TIMEOUT_S + api + lr.SSH_CONNECT_S,       # checkpoint, status, check
              lr.FETCH_TIMEOUT_S + lr.SSH_CHECK_TIMEOUT_S + api,  # final fetch to terminate
              lr.POLL_TIMEOUT_S + api + lr.SSH_CHECK_TIMEOUT_S + lr.POLL_S + lr.SSH_CONNECT_S,
              lr.POLL_TIMEOUT_S + lr.STOP_WAIT_S + lr.STOP_SSH_S + lr.SSH_CONNECT_S)
    assert lr.laptop_heartbeat_gap_s() == gap == 532
    assert lr.SELF_FRESH_S > gap + lr.SELF_TICK_S
    # a dead laptop: the list's end waits until SELF_FRESH_S (plus one tick) after its last
    # heartbeat, and with a checkpoint fetch in flight at exit that heartbeat (the watchdog
    # check's touch after the fetch) lands up to ~12 min after .run/exit: the bound is last
    # heartbeat + SELF_FRESH_S + one tick, up to ~23 min after exit, not "grace after exit"
    # (T-SDb review F3). The grace alone doesn't cover an awake laptop then; the heartbeat
    # does. This line only checks the window is the shorter of the two settings.
    assert lr.SELF_FRESH_S < lr.SELF_GRACE_S


def test_the_ssh_steps_use_the_timeouts_the_sum_counts(tmp_path):
    seen = []

    class Recording(lr.SSHRemote):
        def _ssh(self, command, timeout, stdin=None, text=True):
            seen.append((command.split(";")[0], timeout))
            out = "0\n" if text else b"0\n"
            return subprocess.CompletedProcess([], 0, out, "" if text else b"")
    r = Recording("10.0.0.1", "~/.ssh/k", tmp_path / "kh")
    assert f"ConnectTimeout={lr.SSH_CONNECT_S}" in r.opts
    r.poll(0)
    r.watchdog_alive()
    r.remove_key()
    r.stop()
    assert r.ready()
    assert [t for _, t in seen] == [lr.POLL_TIMEOUT_S, lr.SSH_CHECK_TIMEOUT_S,
                                    lr.SSH_CHECK_TIMEOUT_S, lr.STOP_WAIT_S + lr.STOP_SSH_S,
                                    lr.SSH_CHECK_TIMEOUT_S]
    assert lr.LambdaAPI("https://x", "k", lr.Redactor([])).timeout == lr.API_TIMEOUT_S


def test_every_poll_and_watchdog_check_touches_the_laptops_heartbeat(tmp_path, shim):
    home = tmp_path / "home"
    fake_ssh(shim, home)
    run = home / lr.REMOTE_DIR / ".run"
    run.mkdir(parents=True)
    (run / "pid").write_text(str(os.getpid()))
    (run / "log.txt").write_text("x\n")
    r = lr.SSHRemote("10.0.0.1", tl.KEY_PATH, tmp_path / "kh")
    assert r.poll(0) == (b"x\n", None)
    beat = run / "laptop"
    assert beat.exists()
    os.utime(beat, (1, 1))
    r.watchdog_alive()
    assert beat.stat().st_mtime > 1


# -- the watchdog alone, against the fake API ----------------------------------------------


def _instance(fake: FakeLambda) -> str:
    iid = fake._create({"name": "tinytools-demo-x", "region_name": "us-east-1",
                        "instance_type_name": H100})
    fake.instances[iid]["status"] = "active"
    return iid


def _watchdog(tmp_path, fake, iid, *, key=KEY, deadline_in=60.0, start_within=60.0,
              grace=0.3, check=0.2, fresh=lr.SELF_FRESH_S):
    home = tmp_path / "home"
    (home / lr.SELF_DIR).mkdir(parents=True, exist_ok=True)
    (home / lr.REMOTE_DIR / ".run").mkdir(parents=True, exist_ok=True)
    (home / lr.SELF_DIR / "key").write_text(key)
    args = lr.watchdog_args(instance_id=iid, api=fake.url, deadline_in=deadline_in,
                            start_within=start_within, grace=grace, tick=0.05, check=check,
                            retry=0.1, min_interval=0, rate_wait=0.05, fresh=fresh)
    p = subprocess.Popen([sys.executable, str(SCRIPT), *args], cwd=home,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         start_new_session=True)
    return p, home


def _terminated_at(fake, iid):
    for (m, path, body), t in zip(fake.calls, fake.times, strict=True):
        if (m, path) == TERMINATE and body["instance_ids"] == [iid]:
            return t
    return None


@pytest.fixture
def fake():
    with FakeLambda(KEY, term_polls=1) as f:
        f.times = []
        handle = f.handle

        def timed(*a, **k):
            out = handle(*a, **k)
            while len(f.times) < len(f.calls):
                f.times.append(time.time())
            return out
        f.handle = timed
        yield f


def _finish(p, home):
    out = p.communicate(timeout=30)[0].decode()
    log = (home / lr.SELF_DIR / "log.txt").read_text()
    return p.returncode, out + log


def test_the_watchdog_terminates_at_the_deadline(tmp_path, fake):
    iid = _instance(fake)
    job = subprocess.Popen(["sleep", "60"])  # a job that is still running
    try:
        p, home = _watchdog(tmp_path, fake, iid, deadline_in=1.5)
        (home / lr.REMOTE_DIR / ".run" / "pid").write_text(str(job.pid))
        t0 = time.time()
        code, log = _finish(p, home)
    finally:
        job.kill()
    assert code == 0 and fake.statuses() == ["terminated"]
    assert 1.0 <= _terminated_at(fake, iid) - t0 < 10
    assert "the deadline (max_hours) has passed" in log
    assert not (home / lr.SELF_DIR / "key").exists()  # deleted as soon as it was read
    assert (home / lr.SELF_DIR / "armed").read_text().startswith(f"armed {p.pid}")
    assert KEY not in log


@pytest.mark.parametrize("exit_code", ["0", "3"])  # the list ends, or a command fails
def test_the_watchdog_terminates_a_grace_after_the_list_ends(tmp_path, fake, exit_code):
    iid = _instance(fake)
    p, home = _watchdog(tmp_path, fake, iid, grace=0.5)
    run = home / lr.REMOTE_DIR / ".run"
    (run / "pid").write_text(str(os.getpid()))
    time.sleep(0.3)
    assert fake.count(*TERMINATE) == 0  # running: nothing to do
    (run / "exit").write_text(exit_code + "\n")
    t_end = time.time()
    code, log = _finish(p, home)
    assert code == 0 and fake.statuses() == ["terminated"]
    assert _terminated_at(fake, iid) - t_end >= 0.5  # the laptop's grace came first
    assert "the command list ended" in log and KEY not in log


def test_the_watchdog_terminates_when_the_job_dies_or_never_starts(tmp_path, fake):
    iid = _instance(fake)
    dead = subprocess.Popen(["true"])
    dead.wait()
    p, home = _watchdog(tmp_path, fake, iid)
    (home / lr.REMOTE_DIR / ".run" / "pid").write_text(str(dead.pid))  # no exit file
    assert _finish(p, home)[0] == 0 and fake.statuses() == ["terminated"]

    iid2 = _instance(fake)
    p, home = _watchdog(tmp_path / "b", fake, iid2, start_within=0.5)
    code, log = _finish(p, home)
    assert code == 0 and fake.instances[iid2]["status"] == "terminated"
    assert "the commands never started" in log


def test_the_watchdog_ignores_sigterm_and_leaves_when_the_laptop_terminated_first(tmp_path,
                                                                                    fake):
    iid = _instance(fake)
    p, home = _watchdog(tmp_path, fake, iid)
    wait_for(lambda: (home / lr.SELF_DIR / "armed").exists(), 10, "armed")
    (home / lr.REMOTE_DIR / ".run" / "pid").write_text(str(os.getpid()))
    p.send_signal(signal.SIGTERM)
    p.send_signal(signal.SIGHUP)
    time.sleep(0.3)
    assert p.poll() is None
    fake.instances[iid]["status"] = "terminated"  # the laptop's terminate
    code, log = _finish(p, home)
    assert code == 0 and fake.count(*TERMINATE) == 0 and "nothing left to do" in log


def test_a_fresh_laptop_heartbeat_defers_the_list_end_termination(tmp_path, fake):
    """The laptop is awake and fetching after the grace has passed: its heartbeat
    holds the watchdog off; once it stops, the watchdog terminates a window later."""
    iid = _instance(fake)
    p, home = _watchdog(tmp_path, fake, iid, grace=0.2, fresh=0.8)
    run = home / lr.REMOTE_DIR / ".run"
    (run / "pid").write_text(str(os.getpid()))
    (run / "exit").write_text("0\n")
    t_end = time.time()
    while time.time() - t_end < 2.0:  # 10x the grace, heartbeats every 0.1 s
        (run / "laptop").touch()
        time.sleep(0.1)
        assert fake.count(*TERMINATE) == 0
    t_stop = time.time()
    code, log = _finish(p, home)
    assert code == 0 and fake.statuses() == ["terminated"]
    assert 0.7 <= _terminated_at(fake, iid) - t_stop < 5
    assert "waiting for it" in log and "the command list ended and the laptop has not" in log


def test_a_heartbeat_never_defers_the_deadline_and_a_stale_one_not_the_grace(tmp_path, fake):
    iid = _instance(fake)
    p, home = _watchdog(tmp_path, fake, iid, deadline_in=1.0, grace=0.1, fresh=60)
    run = home / lr.REMOTE_DIR / ".run"
    (run / "pid").write_text(str(os.getpid()))
    (run / "exit").write_text("0\n")
    t0 = time.time()
    while p.poll() is None and time.time() - t0 < 10:
        (run / "laptop").touch()
        time.sleep(0.05)
    code, log = _finish(p, home)
    assert code == 0 and "the deadline (max_hours) has passed" in log
    assert _terminated_at(fake, iid) - t0 < 3

    iid2 = _instance(fake)  # the dead laptop's last heartbeat, long before the watchdog saw it
    p, home = _watchdog(tmp_path / "b", fake, iid2, grace=0.3, fresh=60)
    run = home / lr.REMOTE_DIR / ".run"
    (run / "laptop").touch()
    os.utime(run / "laptop", (time.time() - 120, time.time() - 120))
    (run / "pid").write_text(str(os.getpid()))
    (run / "exit").write_text("0\n")
    t_end = time.time()
    code, log = _finish(p, home)
    assert code == 0 and fake.instances[iid2]["status"] == "terminated"
    assert _terminated_at(fake, iid2) - t_end < 3


def test_the_deadline_counts_from_the_watchdogs_start_not_from_arming(tmp_path, fake):
    """T-SD review R1: GETs fail for longer than the deadline; it terminates anyway."""
    iid = _instance(fake)
    fake.fail[("GET", "/instances/")] = [(503, {"error": {"code": "x", "message": "x"}})] * 60
    t0 = time.time()
    p, home = _watchdog(tmp_path, fake, iid, deadline_in=1.0)
    deadline = t0 + 1.0
    code, log = _finish(p, home)  # term_polls=1, the 503s run out: Lambda shows it ended
    assert code == 0 and fake.statuses() == ["terminated"]
    assert deadline <= _terminated_at(fake, iid) < deadline + 1.5
    assert (home / lr.SELF_DIR / "armed").read_text().startswith("failed: the deadline passed")


def test_a_key_refused_after_arming_is_marked_and_cleared(tmp_path, fake):
    """T-SD review R3: 401 on the periodic check rewrites armed (the pid kept, for the
    laptop's check); an accepted call later writes armed again."""
    iid = _instance(fake)
    fake.also_accept.add(INSTANCE_KEY)
    p, home = _watchdog(tmp_path, fake, iid, key=INSTANCE_KEY, check=0.1)
    armed = home / lr.SELF_DIR / "armed"
    try:
        wait_for(lambda: armed.exists(), 10, "armed")
        (home / lr.REMOTE_DIR / ".run" / "pid").write_text(str(os.getpid()))
        fake.also_accept.discard(INSTANCE_KEY)
        wait_for(lambda: armed.read_text().startswith(selfterm.REFUSED), 10, "refused")
        assert armed.read_text().strip() == f"{selfterm.REFUSED} (HTTP 401), pid {p.pid}"
        assert p.poll() is None
        fake.also_accept.add(INSTANCE_KEY)
        wait_for(lambda: armed.read_text().startswith("armed"), 10, "armed again")
        assert armed.read_text().strip() == f"armed {p.pid}"
    finally:
        p.kill()
        p.wait()
    log = (home / lr.SELF_DIR / "log.txt").read_text()
    assert "Lambda refuses the key (HTTP 401)" in log and INSTANCE_KEY not in log


def test_the_laptops_watchdog_check_reads_the_armed_file(tmp_path, shim):
    home = tmp_path / "home"
    fake_ssh(shim, home)
    (home / lr.SELF_DIR).mkdir(parents=True)
    (home / lr.REMOTE_DIR / ".run").mkdir(parents=True)
    armed = home / lr.SELF_DIR / "armed"
    r = lr.SSHRemote("10.0.0.1", tl.KEY_PATH, tmp_path / "kh")
    live = subprocess.Popen(["sleep", "60"])
    dead = subprocess.Popen(["true"])
    dead.wait()
    try:
        for text, want in [(f"armed {live.pid}", "alive"),
                           (f"{selfterm.REFUSED} (HTTP 401), pid {live.pid}", "refused"),
                           (f"{selfterm.REFUSED} (HTTP 403), pid {dead.pid}", "gone"),
                           (f"armed {dead.pid}", "gone"),
                           (f"failed: GET /instances/x answered {live.pid}", "gone")]:
            armed.write_text(text + "\n")
            assert r.watchdog_alive() == want, text
        armed.unlink()
        assert r.watchdog_alive() == "gone"
    finally:
        live.kill()
        live.wait()


def test_a_key_lambda_refuses_does_not_arm(tmp_path, fake):
    iid = _instance(fake)
    p, home = _watchdog(tmp_path, fake, iid, key="sk-wrong-key-0000")
    code, log = _finish(p, home)
    assert code == 1
    assert (home / lr.SELF_DIR / "armed").read_text().startswith("failed:")
    assert not (home / lr.SELF_DIR / "key").exists() and "sk-wrong-key-0000" not in log


# -- the whole run, with the laptop killed -------------------------------------------------


def _driver(repo, fake, tmp_path, commands, *, max_hours=1.0, grace=0.5, env=None,
            reserve_s=1.0, fresh=0.3):
    tl.write_exp(repo, commands, max_hours=max_hours)
    settings = {"env": env or tl.env_for(fake), "repo": str(repo), "experiment": "demo",
                "remote": str(tmp_path / "remote"), "setup_script": tl.SETUP,
                "reserve_s": reserve_s, "margin_s": 0.5, "rate_wait": tl.RATE_WAIT,
                "self_grace_s": grace, "self_tick_s": 0.05, "self_check_s": 0.2,
                "self_retry_s": 0.1, "self_fresh_s": fresh}
    err = open(tmp_path / "driver.err", "w")
    return subprocess.Popen([sys.executable, str(Path(tl.__file__).with_name("lambda_driver.py")),
                             json.dumps(settings)], stdout=err, stderr=err,
                            env={**os.environ, "PYTHONPATH": str(Path(tl.__file__).parent)})


def _kill_the_laptop_once_the_job_runs(proc, tmp_path):
    run = tmp_path / "remote" / "tinytools" / ".run"
    wait_for(lambda: (run / "log.txt").exists() and "+ sleep" in (run / "log.txt").read_text(),
             30, "the job to start")
    assert proc.poll() is None
    proc.send_signal(signal.SIGKILL)  # no handler, no finally: nothing of the laptop's runs
    proc.wait()
    return run


@pytest.mark.parametrize("commands, exit_code", [
    (["sleep 1"], "0"),             # the list ends with the laptop gone
    (["sleep 1", "exit 3", "echo never"], "3"),  # a failing command
])
def test_the_instance_terminates_itself_after_the_laptop_dies(repo, tmp_path, commands,
                                                             exit_code):
    with FakeLambda(KEY, boot_polls=2, term_polls=1) as fake:
        proc = _driver(repo, fake, tmp_path, commands)
        run = _kill_the_laptop_once_the_job_runs(proc, tmp_path)
        n = fake.count(*TERMINATE)
        assert n == 0 and fake.statuses() == ["active"]
        wait_for(lambda: fake.statuses() == ["terminated"], 30, "self-termination")
        assert (run / "exit").read_text().strip() == exit_code
    log = (tmp_path / "remote" / lr.SELF_DIR / "log.txt").read_text()
    assert "the command list ended and the laptop has not terminated" in log
    row = lr.read_ledger(repo / "runs" / "ledger.csv")[0]  # the laptop died: worst case, as before
    assert float(row["cost_usd"]) == lr.cost_usd(3.29, 3600)
    tl.assert_no_secrets(tl.everything_written(repo, log, (tmp_path / "driver.err").read_text()))


def test_the_instance_terminates_itself_at_max_hours(repo, tmp_path, shim):
    """The laptop is gone and the remote `timeout` doesn't fire either: only the
    watchdog's deadline is left. max_hours 0.004 h = 14.4 s; the grace is long, so the
    list's end can't be what terminates it."""
    timeout_shim(shim, enforce=False)
    with FakeLambda(KEY, boot_polls=2, term_polls=1) as fake:
        proc = _driver(repo, fake, tmp_path, ["sleep 120"], max_hours=0.004, grace=300,
                       reserve_s=4.0)
        run = _kill_the_laptop_once_the_job_runs(proc, tmp_path)
        try:
            wait_for(lambda: fake.statuses() == ["terminated"], 40, "self-termination")
            ended = time.time()
            assert not (run / "exit").exists()  # the job was still running
        finally:
            try:  # the job's session (job.sh, the shim, sleep): what the instance's end does
                os.killpg(int((run / "pid").read_text()), signal.SIGKILL)
            except OSError:
                pass
    log = (tmp_path / "remote" / lr.SELF_DIR / "log.txt").read_text()
    assert "the deadline (max_hours) has passed" in log
    launched = tl.run_json(repo)["launched_at"]
    t_launch = dt.datetime.fromisoformat(launched).timestamp()
    # at launch + max_hours - reserve/4 (1 s here); the launch time is rounded to the second
    assert 0.004 * 3600 - 3 < ended - t_launch < 0.004 * 3600 + 3


def test_a_watchdog_that_does_not_arm_fails_the_run_and_the_laptop_terminates(repo, tmp_path):
    with FakeLambda(KEY, boot_polls=2, term_polls=1) as fake:
        env = {**tl.env_for(fake), lr.INSTANCE_KEY_ENV: INSTANCE_KEY}  # Lambda doesn't know it
        proc = _driver(repo, fake, tmp_path, tl.WRITES, env=env)
        assert proc.wait(timeout=60) == lr.EXIT_FAILED
        assert fake.statuses() == ["terminated"]
    rj = tl.run_json(repo)
    assert "self-termination did not arm: failed: GET /instances/" in rj["status"]
    assert rj["self_termination"]["armed"] is False and rj["terminated"] is True
    assert not (tmp_path / "remote" / "tinytools" / ".run" / "start").exists()  # nothing ran
    text = tl.everything_written(repo, (tmp_path / "driver.err").read_text())
    tl.assert_no_secrets(text)
    assert INSTANCE_KEY not in text


# -- the key never shows -------------------------------------------------------------------


def test_the_key_never_appears_in_argv_logs_or_captures(repo, tmp_path, shim, monkeypatch):
    """Through SSHRemote and a fake ssh: every command line the laptop ran, the
    watchdog's own command line while it ran, every file the run left on the laptop and
    on the instance, and the terminal. The instance gets its own key; the watchdog's
    calls carry it, and the laptop's key never reaches the instance."""
    home = tmp_path / "home"
    fake_ssh(shim, home)
    argv: list[str] = []
    real_run, real_popen = subprocess.run, subprocess.Popen

    def run(cmd, *a, **k):
        argv.append(" ".join(map(str, cmd)) if isinstance(cmd, list) else str(cmd))
        return real_run(cmd, *a, **k)

    class Popen(real_popen):
        def __init__(self, cmd, *a, **k):
            argv.append(" ".join(map(str, cmd)) if isinstance(cmd, list) else str(cmd))
            super().__init__(cmd, *a, **k)
    monkeypatch.setattr(lr.subprocess, "run", run)
    monkeypatch.setattr(lr.subprocess, "Popen", Popen)
    ps: list[str] = []
    tl.write_exp(repo, [*tl.WRITES, "sleep 1"])
    with FakeLambda(KEY, boot_polls=2, term_polls=1) as fake:
        fake.also_accept.add(INSTANCE_KEY)
        env = {**tl.env_for(fake), lr.INSTANCE_KEY_ENV: INSTANCE_KEY}
        exp, path = lr.load_experiment(repo, "demo")
        out = io.StringIO()

        class Watching(lr.SSHRemote):
            def poll(self, offset):  # the process table, while the watchdog runs
                if not ps:
                    ps.append(real_run(["ps", "-A", "-ww", "-o", "args="], capture_output=True,
                                       text=True).stdout)
                return super().poll(offset)
        runner = lr.Runner(repo, exp, path, lr.make_api(env, rate_wait=tl.RATE_WAIT), env,
                           remote_factory=lambda ip: Watching(ip, tl.KEY_PATH, tmp_path / "kh"),
                           approve=100.0, setup_script="cd ~/tinytools && " + tl.SETUP,
                           poll_s=0.1, boot_poll_s=0.02, reserve_s=1.0, margin_s=0.5,
                           confirm_s=5, keep_awake=False, stream=out, self_grace_s=30,
                           self_tick_s=0.05, self_check_s=0.2, self_retry_s=0.1)
        assert runner.run() == 0, out.getvalue()
        assert fake.statuses() == ["terminated"]
        by_instance_key = [c for c, a in zip(fake.calls, fake.auths, strict=True)
                           if a == f"Bearer {INSTANCE_KEY}"]
        assert by_instance_key and all(m == "GET" for m, _, _ in by_instance_key)
    assert ps and "selfterm.py" in ps[0]  # the watchdog was up while the job ran
    assert any("selfterm.py" in a for a in argv)
    rj = tl.run_json(repo)
    assert rj["self_termination"]["armed"] is True
    assert rj["self_termination"]["key"] == lr.INSTANCE_KEY_ENV
    assert rj["self_termination"]["key_removed"] is True
    assert not (home / lr.SELF_DIR / "key").exists()
    on_instance = "\n".join(p.read_text(errors="replace") for p in home.rglob("*")
                            if p.is_file() and p.name != "selfterm.py")
    written = tl.everything_written(repo, out.getvalue(), on_instance)
    tl.assert_no_secrets(written)
    # command lines: ssh's own argv holds the SSH key's path (-i), never an API key
    everything = "\n".join([written, *argv, ps[0]])
    assert INSTANCE_KEY not in everything and KEY not in everything
    assert "self-termination armed" in out.getvalue()


def test_the_redactor_and_doctor_know_the_instance_key(tmp_path, capsys):
    env = {"LAMBDA_API_KEY": KEY, lr.INSTANCE_KEY_ENV: INSTANCE_KEY}
    assert lr.make_api(env).redact(f"x {INSTANCE_KEY} y") == "x [redacted] y"
    with FakeLambda(KEY) as f:
        env["LAMBDA_API_URL"] = f.url
        assert lr.cmd_doctor(tmp_path, env, lr.make_api(env)) == 1
        out = capsys.readouterr().out
        assert f"FAIL  {lr.INSTANCE_KEY_ENV} at" in out and "HTTP 401" in out
        f.also_accept.add(INSTANCE_KEY)
        lr.cmd_doctor(tmp_path, env, lr.make_api(env))
        out = capsys.readouterr().out
        assert f"ok    the API answers {lr.INSTANCE_KEY_ENV}" in out
        assert f"ok    {lr.INSTANCE_KEY_ENV}: set ({len(INSTANCE_KEY)} characters)" in out
    assert INSTANCE_KEY not in out and KEY not in out


# -- the laptop's side of R1 and R3 ---------------------------------------------------------


def _runner(repo, fake, tmp_path, remote_cls, env, **kw):
    exp, path = lr.load_experiment(repo, "demo")
    out = io.StringIO()
    remotes = []

    def factory(ip):
        remotes.append(remote_cls(tmp_path / "remote"))
        return remotes[-1]
    runner = lr.Runner(repo, exp, path, lr.make_api(env, rate_wait=tl.RATE_WAIT), env,
                       remote_factory=factory, approve=100.0, setup_script=tl.SETUP,
                       poll_s=0.05, boot_poll_s=0.02, reserve_s=1.0, margin_s=0.5,
                       confirm_s=5, keep_awake=False, stream=out, self_tick_s=0.05,
                       self_retry_s=0.1, **{"share_laptop_key": True, **kw})
    return runner, out, remotes


def test_the_laptop_computes_the_deadline_just_before_starting_the_watchdog(repo, tmp_path):
    """T-SD review R1: the copies before the start (3 s here) don't shift the deadline."""
    called = []

    class SlowCopies(LocalRemote):
        def arm(self, script, key, args, timeout):
            time.sleep(3.0)  # the script's and the key's ssh copies

            def timed():
                called.append(time.time())
                return args()
            return super().arm(script, key, timed, timeout)
    tl.write_exp(repo, tl.WRITES)
    with FakeLambda(KEY, boot_polls=2, term_polls=1) as fake:
        runner, out, remotes = _runner(repo, fake, tmp_path, SlowCopies, tl.env_for(fake))
        assert runner.run() == 0, out.getvalue()
    argv = remotes[0].argv[0]
    sent = float(argv[argv.index("--deadline-in") + 1])
    end = lr.self_end(runner.hard_end, runner.reserve_s)
    assert abs(sent - (end - called[0])) <= 1.0
    assert tl.run_json(repo)["self_termination"]["deadline_in_s"] == sent


def test_a_refused_key_is_said_loudly_and_the_laptop_still_terminates(repo, tmp_path):
    """T-SD review R3, the laptop's side: the instance's key is revoked mid-run; the
    laptop's check reads 'failed: key refused', says so once, loudly, and the run goes
    on to its own terminate (the laptop is awake: it saw it)."""
    class Revoking(LocalRemote):
        def start(self, seconds):
            super().start(seconds)
            fake.also_accept.discard(INSTANCE_KEY)  # revoked once the commands run
    tl.write_exp(repo, [*tl.WRITES, "sleep 3"])
    with FakeLambda(KEY, boot_polls=2, term_polls=1) as fake:
        fake.also_accept.add(INSTANCE_KEY)
        env = {**tl.env_for(fake), lr.INSTANCE_KEY_ENV: INSTANCE_KEY}
        runner, out, _ = _runner(repo, fake, tmp_path, Revoking, env, status_check_s=0.2,
                                 self_check_s=0.1)
        assert runner.run() == 0, out.getvalue()
        assert fake.statuses() == ["terminated"]
    text = out.getvalue()
    assert text.count("LAMBDA REFUSES THE INSTANCE'S KEY") == 1, text
    assert "WATCHDOG IS GONE" not in text
    assert tl.run_json(repo)["self_termination"]["key_refused"] is True
    assert INSTANCE_KEY not in text


# -- R7: no separate instance key, no run (unless attended and said so) ----------------------


def test_run_and_doctor_refuse_the_laptops_own_key_unless_told(repo, tmp_path, monkeypatch,
                                                                capsys):
    r = lr.instance_key_refusal
    assert "is not set" in r({"LAMBDA_API_KEY": KEY}, False)
    assert lr.SHARE_FLAG in r({"LAMBDA_API_KEY": KEY}, False)
    assert "same key" in r({"LAMBDA_API_KEY": KEY, lr.INSTANCE_KEY_ENV: KEY}, False)
    assert r({"LAMBDA_API_KEY": KEY}, True) is None
    assert r({"LAMBDA_API_KEY": KEY, lr.INSTANCE_KEY_ENV: INSTANCE_KEY}, False) is None
    monkeypatch.delenv(lr.INSTANCE_KEY_ENV, raising=False)
    tl.write_exp(repo, tl.WRITES)
    with FakeLambda(KEY) as fake:
        for k, v in tl.env_for(fake).items():
            monkeypatch.setenv(k, v)
        assert lr.main(["run", "demo", "--approve", "100"], root=repo) == lr.EXIT_REFUSED
        assert fake.count("POST", "/instance-operations/launch") == 0
        err = capsys.readouterr().err
        assert f"{lr.INSTANCE_KEY_ENV} is not set" in err and lr.SHARE_FLAG in err
        env = tl.env_for(fake)
        assert lr.cmd_doctor(tmp_path, env, lr.make_api(env)) == 1
        assert f"FAIL  {lr.INSTANCE_KEY_ENV}: not set: `run` refuses" in capsys.readouterr().out
        lr.cmd_doctor(tmp_path, env, lr.make_api(env), share_laptop_key=True)
        assert f"ok    {lr.INSTANCE_KEY_ENV}: not set; {lr.SHARE_FLAG}" in capsys.readouterr().out
    assert KEY not in err


def test_a_padded_copy_of_the_laptops_key_is_the_same_key(tmp_path, capsys):
    """T-SDb review F1: both values are stripped before they are compared, in run's
    refusal and in doctor, as the watchdog strips its key file."""
    r = lr.instance_key_refusal
    for padded in (f"{KEY} ", f" {KEY}", f"{KEY}\n", f"\t{KEY}  "):
        assert "same key" in r({"LAMBDA_API_KEY": KEY, lr.INSTANCE_KEY_ENV: padded}, False)
        assert "same key" in r({"LAMBDA_API_KEY": padded, lr.INSTANCE_KEY_ENV: KEY}, False)
    assert "is not set" in r({"LAMBDA_API_KEY": KEY, lr.INSTANCE_KEY_ENV: "   "}, False)
    assert lr.instance_key({"LAMBDA_API_KEY": KEY, lr.INSTANCE_KEY_ENV: f" {INSTANCE_KEY} "}) \
        == (lr.INSTANCE_KEY_ENV, INSTANCE_KEY)
    assert lr.instance_key({"LAMBDA_API_KEY": f"{KEY}\n", lr.INSTANCE_KEY_ENV: " "}) \
        == ("LAMBDA_API_KEY", KEY)
    with FakeLambda(KEY) as fake:
        env = {**tl.env_for(fake), lr.INSTANCE_KEY_ENV: f"{KEY} "}
        assert lr.cmd_doctor(tmp_path, env, lr.make_api(env)) == 1
        out = capsys.readouterr().out
    assert f"FAIL  {lr.INSTANCE_KEY_ENV}: set ({len(KEY)} characters), a key other" in out
    assert KEY not in out


def test_a_runner_built_directly_refuses_the_laptops_key_before_launch(repo, tmp_path):
    """T-SDb review F1: the refusal lives in Runner too, so a caller that builds it
    without main() (a T7 orchestrator) can't share the laptop's key silently."""
    tl.write_exp(repo, tl.WRITES)
    with FakeLambda(KEY, boot_polls=1, term_polls=1) as fake:
        for own in (None, KEY, f"{KEY} "):
            env = tl.env_for(fake) if own is None else {**tl.env_for(fake),
                                                        lr.INSTANCE_KEY_ENV: own}
            runner, out, _ = _runner(repo, fake, tmp_path, LocalRemote, env,
                                     share_laptop_key=False)
            assert runner.run() == lr.EXIT_REFUSED
            assert lr.SHARE_FLAG in out.getvalue() and KEY not in out.getvalue()
        assert fake.count("POST", "/instance-operations/launch") == 0
        runner, out, _ = _runner(repo, fake, tmp_path, LocalRemote, tl.env_for(fake),
                                 share_laptop_key=False)
        runner.state.instance_id = "i-x"
        with pytest.raises(RuntimeError, match="is not set"):  # _arm checks it again
            runner._arm(10)


def test_the_instance_gets_the_stripped_key(repo, tmp_path):
    """T-SDb review F1: what goes over SSH stdin is ``key.strip()``."""
    sent = []

    class Recording(LocalRemote):
        def arm(self, script, key, args, timeout):
            sent.append(key)
            return super().arm(script, key, args, timeout)
    tl.write_exp(repo, tl.WRITES)
    with FakeLambda(KEY, boot_polls=1, term_polls=1) as fake:
        fake.also_accept.add(INSTANCE_KEY)
        env = {**tl.env_for(fake), lr.INSTANCE_KEY_ENV: f"  {INSTANCE_KEY}\n"}
        runner, out, _ = _runner(repo, fake, tmp_path, Recording, env, share_laptop_key=False)
        assert runner.run() == 0, out.getvalue()
        assert fake.statuses() == ["terminated"]
    assert sent == [INSTANCE_KEY]
    assert INSTANCE_KEY not in out.getvalue()
