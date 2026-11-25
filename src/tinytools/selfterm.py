"""The instance's own watchdog: it terminates the instance through Lambda's API, so a
laptop that sleeps, loses its network or dies can't leave it billing (post 10's
decision H8 (b); ``docs/lambda-playbook.md``, rule 5).

The runner (``lambda_run.Runner._arm``) copies this file to the instance, sends the
API key over SSH *stdin* into a 0600 file outside the repo copy, and starts it
detached (``nohup setsid``, its own session, so stopping the job's session can't
reach it) **before** the repo is copied or anything else runs. It then:

1. reads the key file and deletes it at once: from then on the key exists on the
   instance only in this process's memory (not in a file, an environment, or argv);
2. checks the key with ``GET /instances/<own id>`` and writes ``armed <pid>`` (or
   ``failed: ...``; the runner refuses to go on without ``armed``);
3. every ``tick`` seconds, decides (:func:`decide`, pure) whether to terminate:
   - the instance's deadline (launch + ``max_hours`` - a margin) has passed;
   - the command list ended (``.run/exit`` written, whatever the exit code; or the
     job's pid is gone without one) ``grace`` seconds ago, and the laptop's
     heartbeat is stale: the grace is the laptop's time to fetch and terminate
     itself, which it normally does first; while the laptop's newest heartbeat
     (``.run/laptop``, touched by every poll, or ``.run/fetch-N``, touched by every
     fetch) is under ``fresh`` seconds old the laptop is at work, and the watchdog
     waits for it (never past the deadline);
   - the job never started within ``start_within`` seconds (setup failed or hung
     while the laptop was away);
4. then sends terminate for its own id, and re-sends it every ``retry`` seconds
   until Lambda shows the instance ended (or the instance, and this process with
   it, is gone).

Every clock it keeps is ``time.monotonic()`` from the top of :func:`main` (the
deadline included: arming's retries count against it, and a wall-clock step can't
move it). Every ``check`` seconds it also asks Lambda for its instance and exits if it
has ended (the laptop terminated it first; on a real instance this process dies with
it anyway). If Lambda answers 401 or 403 to any call after arming (the key was
revoked or expired), it rewrites ``armed`` to ``failed: key refused (HTTP N), pid
<pid>``, which the laptop's check reads and warns about, and goes on (a deadline
still sends terminate, retried); a later accepted call writes ``armed <pid>`` again.
It ignores SIGTERM, SIGHUP and SIGINT; only SIGKILL or the instance's end stops it.
Every line it logs passes through a redactor of the key.

Standard library only, and Python 3.8+ (the instance's system ``python3`` runs it,
before ``uv sync``). Not imported by the runner except for its source text and the
pure :func:`decide`, which the tests check directly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time
import urllib.error
import urllib.request

ENDED = ("terminated", "preempted")
ARMED = "armed"
REFUSED = "failed: key refused"  # armed rewritten: Lambda refuses the key after arming
DEADLINE = "deadline"  # arm(): the deadline passed before the key was confirmed
ARM_TIMEOUT_S = 90  # the first GET of the instance must succeed within this
RATE_RETRIES = 6


def decide(now: float, deadline: float, start_by: float, job: str,
           ended_at: float | None, grace: float, beat_age: float | None = None,
           fresh: float = 0.0) -> str | None:
    """Why the instance must terminate now, or ``None``. Pure.

    ``job`` is ``"waiting"`` (no ``.run/pid`` yet), ``"running"`` or ``"ended"``
    (``.run/exit`` exists, or the pid is gone without one); ``ended_at`` is when this
    watchdog first saw it ended; ``beat_age`` how long ago the laptop's newest
    heartbeat was (``None``: never seen). After the grace, a heartbeat younger than
    ``fresh`` defers the list-end termination: the laptop is fetching or about to
    terminate. Nothing defers the deadline."""
    if now >= deadline:
        return "the deadline (max_hours) has passed"
    if job == "ended" and ended_at is not None and now >= ended_at + grace:
        if beat_age is not None and beat_age < fresh:
            return None  # the laptop is at work: its turn
        return "the command list ended and the laptop has not terminated the instance"
    if job == "waiting" and now >= start_by:
        return "the commands never started"
    return None


def job_state(run_dir: str) -> str:
    """``waiting``, ``running`` or ``ended``, from job.sh's files in ``run_dir``."""
    if os.path.exists(os.path.join(run_dir, "exit")):
        return "ended"
    try:
        with open(os.path.join(run_dir, "pid")) as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return "waiting"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        # job.sh writes exit just before it ends: look again before calling it died
        return "ended"
    except OSError:  # PermissionError: alive, another user's
        pass
    return "running"


def newest_beat(run_dir: str) -> float | None:
    """The mtime of the laptop's newest heartbeat in ``run_dir``: ``laptop`` (every
    poll touches it) or ``fetch-N`` (every fetch touches one); ``None`` if none."""
    try:
        names = os.listdir(run_dir)
    except OSError:
        return None
    newest = None
    for name in names:
        if name == "laptop" or name.startswith("fetch-"):
            try:
                m = os.stat(os.path.join(run_dir, name)).st_mtime
            except OSError:
                continue
            newest = m if newest is None else max(newest, m)
    return newest


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # never send the key on to another host


class Watchdog:
    def __init__(self, a: argparse.Namespace, key: str) -> None:
        self.a = a
        self._key = key
        self.base = a.api.rstrip("/")
        self.opener = urllib.request.build_opener(_NoRedirect)
        self.log_f = open(a.log, "a", encoding="utf-8") if a.log else sys.stderr
        self._last = 0.0
        self.armed = False  # arm() confirmed the key
        self.refused = False  # since arming, Lambda's last word on the key was 401/403

    def redact(self, text: str) -> str:
        if self._key:
            text = text.replace(self._key, "[redacted]")
        return re.sub(r"(?i)bearer\s+(?!\[redacted\])\S+", "Bearer [redacted]", text)

    def say(self, msg: str) -> None:
        try:
            self.log_f.write(self.redact(f"[{time.strftime('%H:%M:%S')}] {msg}") + "\n")
            self.log_f.flush()
        except (OSError, ValueError):
            pass

    def call(self, method: str, path: str, body: dict | None = None):
        """``(status, data)``; status ``None`` when no answer came. Never raises."""
        for attempt in range(RATE_RETRIES + 1):
            wait = self._last + self.a.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            req = urllib.request.Request(
                self.base + path, method=method,
                data=None if body is None else json.dumps(body).encode(),
                headers={"Authorization": "Bearer " + self._key, "Accept": "application/json",
                         "Content-Type": "application/json",
                         "User-Agent": "tinytools-selfterm"})
            try:
                with self.opener.open(req, timeout=30) as r:
                    status, payload, headers = r.status, r.read(), r.headers
            except urllib.error.HTTPError as e:
                status, headers = e.code, e.headers
                try:
                    payload = e.read()
                except Exception:  # noqa: BLE001
                    payload = b""
            except Exception as e:  # noqa: BLE001 - no answer: the caller retries
                self.say(f"{method} {path}: no answer: {type(e).__name__}")
                return None, None
            if status == 429 and attempt < RATE_RETRIES:
                after = headers.get("Retry-After") if headers is not None else None
                try:
                    delay = float(after)
                except (TypeError, ValueError):
                    delay = self.a.rate_wait * 2 ** attempt
                time.sleep(min(15 * self.a.rate_wait, delay))
                continue
            try:
                data = json.loads(payload).get("data") if 200 <= status < 300 else None
            except (ValueError, AttributeError):
                data = None
            if not 200 <= status < 300:
                self.say(f"{method} {path}: HTTP {status}")
            self._key_status(status)
            return status, data
        return 429, None

    def _key_status(self, status: int) -> None:
        """After arming: a 401/403 rewrites ``armed`` so the laptop sees the key is
        refused; a later 2xx restores it. Never raises."""
        if not self.armed:
            return
        try:
            if status in (401, 403) and not self.refused:
                self.refused = True
                self.mark(f"{REFUSED} (HTTP {status}), pid {os.getpid()}")
                self.say(f"Lambda refuses the key (HTTP {status}): this watchdog can't "
                         "terminate the instance; marked for the laptop. Still trying")
            elif 200 <= status < 300 and self.refused:
                self.refused = False
                self.mark(f"{ARMED} {os.getpid()}")
                self.say("Lambda accepts the key again; armed")
        except OSError as e:
            self.say(f"writing {self.a.armed} failed: {type(e).__name__}")

    def instance_status(self) -> tuple[int | None, str | None]:
        status, data = self.call("GET", f"/instances/{self.a.instance}")
        return status, (data or {}).get("status") if isinstance(data, dict) else None

    def arm(self, deadline: float) -> str:
        """The key works for this instance: write ``armed <pid>`` and return
        :data:`ARMED`; else ``failed: ...`` and ``"failed"``; :data:`DEADLINE` if the
        deadline (monotonic) passed while the first GET kept failing (the caller then
        terminates: the deadline counts from the top of :func:`main`)."""
        t0 = time.monotonic()
        while True:
            status, inst = self.instance_status()
            if status is not None and 200 <= status < 300 and inst not in ENDED:
                self.mark(f"{ARMED} {os.getpid()}")
                self.armed = True
                self.say(f"armed: instance {self.a.instance} is {inst}; the key is in memory "
                         "only (its file is deleted)")
                return ARMED
            answered = status if status is not None else "nothing"
            if status not in (401, 403) and time.monotonic() >= deadline:
                self.mark(f"failed: the deadline passed while GET /instances/"
                          f"{self.a.instance} answered {answered}; terminating")
                return DEADLINE
            if status in (401, 403) or time.monotonic() - t0 > ARM_TIMEOUT_S:
                self.mark(f"failed: GET /instances/{self.a.instance} answered {answered}")
                return "failed"
            time.sleep(min(2.0, self.a.tick))

    def mark(self, text: str) -> None:
        tmp = self.a.armed + ".tmp"
        with open(tmp, "w") as f:
            f.write(text + "\n")
        os.replace(tmp, self.a.armed)

    def terminate(self, reason: str) -> None:
        """Terminate, re-sent every ``retry`` s, until Lambda shows the instance ended."""
        self.say(f"terminating {self.a.instance}: {reason}")
        while True:
            status, data = self.call("POST", "/instance-operations/terminate",
                                     {"instance_ids": [self.a.instance]})
            self.say(f"terminate sent: HTTP {status if status is not None else 'no answer'}")
            time.sleep(self.a.retry)
            code, inst = self.instance_status()
            if inst in ENDED or (code == 404 and status is not None and 200 <= status < 300):
                self.say(f"Lambda shows {self.a.instance} {inst or 'gone'}; done")
                return

    def loop(self, t0: float) -> None:
        """Watch until a reason to terminate (then terminate) or Lambda shows the
        instance ended. ``t0``: ``time.monotonic()`` at the top of :func:`main`."""
        a = self.a
        deadline, start_by = t0 + a.deadline_in, t0 + a.start_within
        ended_at = None
        last_check = time.monotonic()
        beat_seen: float | None = None  # the newest heartbeat's mtime, as last seen
        beat_at: float | None = None  # when it was touched, on this monotonic clock
        waiting_said = False
        self.say(f"watching: deadline in {deadline - time.monotonic():.0f} s, grace "
                 f"{a.grace:.0f} s after the commands end (longer while the laptop's "
                 f"heartbeat is under {a.fresh:.0f} s old), start within "
                 f"{start_by - time.monotonic():.0f} s")
        while True:
            now = time.monotonic()
            try:
                job = job_state(a.run_dir)
                beat = newest_beat(a.run_dir)
            except Exception as e:  # noqa: BLE001 - the deadline still counts
                self.say(f"reading the job's state failed: {type(e).__name__}")
                job, beat = "running", None
            if beat is not None and beat != beat_seen:
                # first sight: its age by the wall clock (never negative); after that a
                # change is a touch since the last tick
                beat_at = now - max(0.0, time.time() - beat) if beat_seen is None else now
                beat_seen = beat
            beat_age = None if beat_at is None else now - beat_at
            if job == "ended" and ended_at is None:
                ended_at = now
                self.say(f"the command list ended; terminating in {a.grace:.0f} s unless the "
                         "laptop does first")
            elif job != "ended":
                ended_at, waiting_said = None, False  # a restarted job (start() clears .run/exit)
            reason = decide(now, deadline, start_by, job, ended_at, a.grace, beat_age, a.fresh)
            if reason:
                self.terminate(reason)
                return
            if (job == "ended" and ended_at is not None and now >= ended_at + a.grace
                    and not waiting_said):
                waiting_said = True
                self.say(f"the grace has passed, but the laptop's heartbeat is "
                         f"{beat_age:.0f} s old: waiting for it (until it is {a.fresh:.0f} s "
                         "old, or the deadline)")
            if now - last_check >= a.check:
                last_check = now
                code, inst = self.instance_status()
                if inst in ENDED:
                    self.say(f"Lambda shows {a.instance} {inst}; nothing left to do")
                    return
            time.sleep(a.tick)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="the instance's self-termination watchdog")
    p.add_argument("--instance", required=True)
    p.add_argument("--api", required=True)
    p.add_argument("--key-file", required=True)
    p.add_argument("--run-dir", required=True, help="the repo copy's .run directory")
    p.add_argument("--armed", required=True, help="where to write armed / failed")
    p.add_argument("--log", default="")
    p.add_argument("--deadline-in", type=float, required=True)
    p.add_argument("--start-within", type=float, required=True)
    p.add_argument("--grace", type=float, required=True)
    p.add_argument("--fresh", type=float, default=600.0,
                   help="a laptop heartbeat younger than this defers the list-end termination")
    p.add_argument("--tick", type=float, default=15.0)
    p.add_argument("--check", type=float, default=300.0)
    p.add_argument("--retry", type=float, default=30.0)
    p.add_argument("--min-interval", type=float, default=1.0)
    p.add_argument("--rate-wait", type=float, default=1.0)
    return p.parse_args(argv)


def protect() -> None:
    """Ignore the polite signals; ask (best effort) that the OOM killer pass this over."""
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)
    path = f"/proc/{os.getpid()}/oom_score_adj"
    if os.path.exists(path):
        os.system(f"echo -1000 | sudo -n tee {path} >/dev/null 2>&1")


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()  # the deadline counts from here: arming's retries count against it
    a = parse_args(argv)
    protect()
    try:
        with open(a.key_file) as f:
            key = f.read().strip()
    finally:
        try:
            os.remove(a.key_file)
        except OSError:
            pass
    w = Watchdog(a, key)
    if not key:
        w.mark("failed: the key file was empty")
        return 1
    armed = w.arm(t0 + a.deadline_in)
    if armed == DEADLINE:
        w.terminate("the deadline (max_hours) has passed")
        return 0
    if armed != ARMED:
        return 1
    try:
        w.loop(t0)
    except Exception as e:  # noqa: BLE001 - last resort: still try to terminate
        w.say(f"watchdog error {type(e).__name__}: {e}; terminating")
        w.terminate("the watchdog itself failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
