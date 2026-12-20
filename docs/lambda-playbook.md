# Running tinytools experiments on Lambda Cloud

This is the procedure every GPU run in this repo follows, from "I want to run X" to "the
numbers are in `outputs/` and the instance is gone". It exists because a cloud GPU bills by
the hour whether or not anything useful is happening, and because a result is only worth
publishing if someone else can rerun it from what's written down.

> Status: built and tested against a local fake of Lambda's API (`tests/test_lambda_run.py`,
> `tests/test_lambda_spend.py`), including the real API's behaviour the first version
> missed (spend-safety review, 2026-11-21): terminate answers with Instance objects,
> terminate is refused while a VM boots, 429 rate limits, `unhealthy` and `preempted`
> statuses, a new instance missing from the list for a while, redirects, and answers cut
> off mid-body. It has since run against real Lambda for posts 9 and 10: 17 launches,
> 16 of which got an instance (one was refused for capacity); `runs/ledger.csv` lists every
> one, and each run's `runs/<date>-<exp>/run.json` is committed. The instance's
> self-termination (rule 5; decided for post 10 on 2026-11-24; spend-safety review fixes
> the same day) is tested against the same fake (`tests/test_lambda_selfterm.py`), and has
> been armed on every real run since post 10's kill test (2026-11-25), where the instance
> terminated itself after the runner was killed mid-setup. "The first real run" below is
> the checklist those first runs followed.

The runner is `src/tinytools/lambda_run.py` (standard library only), called through
`scripts/lambda.sh`. It is Python rather than bash so the API key travels in a request
header (a `curl` command line would show it to `ps`), the cleanup can ignore a second Ctrl-C
while it terminates, and the whole flow is tested against a fake API.

## The rules

1. **Nothing launches without an approved estimate.** `run` prints the instance type, the
   live hourly price from Lambda's API, the expected and worst-case hours and cost, and what
   is left of the experiment's cap and of the post's cap ($50 per post, summed over all the
   post's experiments). It refuses if the worst case (price x `max_hours`) is more than
   either. It launches only when the author approves: typing `yes` at the prompt, or
   `--approve USD` with a figure at least the worst case.
2. **Billing stops only when the instance is terminated through the API.** Shutting the machine
   down from inside does not stop the bill. So the runner terminates from the laptop: on
   success, on any error, on Ctrl-C or SIGTERM/SIGHUP, and when the hard time limit is reached,
   and it keeps trying until Lambda confirms. The instance also terminates itself (rule 5), as
   a backstop for a laptop that sleeps, goes offline or dies; the laptop's termination is
   unchanged and normally comes first.
3. **Every run ends with a check that nothing is left running.** `run` lists the account's
   instances last. An instance of this run that is still up (a lost launch that showed up
   late) is terminated there; any other `tinytools-*` is printed as `STILL UP`. If termination
   is not confirmed, or another `tinytools-*` instance is up, `run` exits **3**: `down` the
   instance by hand before anything else.
4. **Every run leaves a record.** `runs/<date>-<experiment>/run.json`, and a row in
   `runs/ledger.csv` (below).
5. **Secrets never leave `lambda.env`, except one API key the instance holds in memory for
   its own termination.** `lambda.env` is gitignored. The runner reads keys from it and never
   prints them; `doctor` shows key names and lengths only, and every line the runner writes
   (terminal, log, `run.json`, ledger) passes through a redactor that replaces the API keys,
   any `Bearer ...` token, and the SSH key's path (as written, `~`-expanded and absolute).
   Nothing else is redacted: the SSH key's *name* at Lambda is not a secret, and scrubbing a
   short name like `h100` would garble every line containing it.

   **The instance gets an API key for the run, so it can terminate itself** (decided for
   post 10: a laptop that sleeps must not leave an instance billing). Which key:
   either `LAMBDA_INSTANCE_API_KEY`, a second key made in the dashboard for this alone, or a
   copy of the laptop's own `LAMBDA_API_KEY`. Without a separate key (or with the same
   value as `LAMBDA_API_KEY`, compared after stripping spaces) `run` refuses (exit 2,
   nothing started) and `doctor` fails, unless `--share-laptop-key` is given on that very
   command (`run EXP --share-laptop-key`, `doctor --share-laptop-key`); a `Runner` built
   in code refuses the same way unless given `share_laptop_key=True`. **Sharing is a
   supported choice for any run, attended or unattended** (the author's decision, 2026-11-24):
   the flag stays explicit on every command, so sharing is never a default. The risk: the
   instance then holds the laptop's full-access key in the watchdog's memory for the
   run's life, and it can't be revoked mid-run without breaking the laptop's own calls
   (its terminate included). The remedy: **rotate the laptop key** (delete and recreate
   `LAMBDA_API_KEY` in the dashboard, update `lambda.env`) after the post's runs, and at
   once after any run whose instance was not confirmed terminated or whose log shows
   anything unexpected. `run.json` records which key setting the instance got
   (`self_termination.key`). Its safeguards:

   - **In transit:** sent as ssh's *stdin* into a file made under `umask 077` (mode 0600) in
     `~/.tinytools-selfterm/`, outside the repo copy, where no `fetch` pattern can reach it
     (patterns are relative to `~/tinytools` and may not contain `..`). It is never in a
     command line (`ps`), an environment variable, the repo copy, a capture or a log; a test
     checks every command line the laptop runs, the watchdog's own, every file left on the
     laptop and on the instance, and the terminal (`tests/test_lambda_selfterm.py`).
   - **On the instance:** the watchdog (`src/tinytools/selfterm.py`, standard library only,
     run by the system `python3`) is started **first**, right after SSH answers and before
     the repo is copied or `uv sync` runs. It reads the key file and deletes it at once: from
     then on the key exists only in that process's memory, before any third-party code (the
     dependencies, a model's code) runs on the instance. The arming step removes the file
     again either way, and so does the cleanup (`run.json`: `self_termination.key_removed`).
     The commands run as the same user, so this is not isolation from a hostile command
     (Ubuntu's default `kernel.yama.ptrace_scope = 1` stops a process that isn't an
     ancestor from reading the watchdog's memory, but the `ubuntu` user can `sudo`); the
     experiments' commands are this repo's own.
   - **What it does with the key:** only `GET /instances/<its own id>` and `terminate` of its
     own id, to Lambda's base URL; redirects are not followed; every line it logs is
     redacted. If Lambda refuses the key after arming (401 or 403: revoked, expired), the
     watchdog rewrites `~/.tinytools-selfterm/armed` to `failed: key refused (HTTP N), pid
     <pid>` and keeps trying; the laptop's 5-minute check reads that file (not just the pid)
     and says once, loudly, `LAMBDA REFUSES THE INSTANCE'S KEY`. The run goes on: the
     laptop, awake to see the warning, still terminates as always, so stopping the run
     would only throw away its work; from then on stay with it until `terminated`, as
     when the watchdog is gone. An accepted call later writes `armed <pid>` again.
   - **Scope and rotation:** as far as this repo knows, a Lambda API key carries the
     account's full access, with no per-action or per-instance scope, so a leaked key could
     launch instances. A separate `LAMBDA_INSTANCE_API_KEY` is used for nothing else and
     can be deleted in the dashboard without touching the laptop's key; with
     `--share-laptop-key` the laptop's key is the one to rotate. Either way, delete and
     recreate the key the instance held after each post's runs, and at once after any run
     whose instance was not confirmed terminated or whose log shows anything unexpected. If
     the dashboard offers scopes or an expiry, use the narrowest that still allows reading
     instances and terminating (and an expiry past the run's `max_hours`), and update this
     page.
6. **Numbers in a post come from fetched captures, never from a terminal scrollback.**

Exit codes of `run`: **0** done and terminated; **1** the run failed (or succeeded but a
`fetch` pattern matched nothing it wrote), its instance confirmed terminated; **2** refused before launching (nothing started); **3** termination not confirmed,
or another `tinytools-*` instance still up (an instance may be billing). `down` exits 3 too
when it can't confirm.

## One-time setup

| step | how | what goes wrong |
|---|---|---|
| Lambda account and API key | dashboard, API keys | - |
| `lambda.env` | `cp lambda.env.example lambda.env`, fill in `LAMBDA_API_KEY`, `LAMBDA_SSH_KEY_NAME`, `LAMBDA_SSH_KEY` | the SSH key path must be the private key, not the `.pub` |
| SSH key registered with Lambda | dashboard, SSH keys, from this laptop's public key | a key registered from another machine won't match |
| key loaded | `ssh-add --apple-use-keychain <key>` | a passphrase key not in the agent makes every SSH step fail (the runner never prompts) |
| instance key (or share) | dashboard, API keys: a second key; `LAMBDA_INSTANCE_API_KEY=` in `lambda.env`; or none, and `--share-laptop-key` on every `run` and `doctor` | unset (or equal to `LAMBDA_API_KEY`), `run` refuses and `doctor` fails without `--share-laptop-key`; sharing puts the laptop's full-access key on the instance: rotate it after the post's runs (rule 5) |
| check | `scripts/lambda.sh doctor` | checks all of the above without launching |

`doctor` checks: `lambda.env` exists; each key is set (name and length shown); ssh,
ssh-keygen, rsync, git and caffeinate are installed; the key path is not a `.pub`; the
private key exists and its public half is readable; it is usable without a prompt (no
passphrase, or loaded in ssh-agent); the API answers with this key, and **at which base URL**;
a key named `LAMBDA_SSH_KEY_NAME` is registered at Lambda and its fingerprint is this
laptop's key's; no `tinytools-*` instance is up; and the key the instance's watchdog will get:
`LAMBDA_INSTANCE_API_KEY` is set, differs from `LAMBDA_API_KEY`, and the API answers it (unset
fails, as `run` refuses, unless `doctor --share-laptop-key`). Optional settings: `LAMBDA_REGION` (default:
the first region with capacity), `LAMBDA_API_URL` (default `https://cloud.lambda.com/api/v1`,
the base in Lambda's API reference at docs.lambda.com).

**Redirects are never followed.** urllib would send the `Authorization` header on to the new
host and turn a POST (launch, terminate) into a body-less GET. A 3xx is an error that names
its `Location`; if that is Lambda's new address, set `LAMBDA_API_URL` to it. `doctor` shows it.

**Rate limits.** Lambda allows 1 request per second and 1 launch per 12 seconds. Requests to
Lambda are spaced 1 s apart, and a 429 is retried after 1, 2, 4, 8, 15, 15 s (or its
`Retry-After`). Errors keep Lambda's `request_id`, for a support ticket.

## An experiment is a file

Each experiment is `experiments/<name>.toml`, committed before it runs:

```toml
name = "milestone0"
post = 9                             # required: the $50 cap is summed per post
instance_type = "gpu_1x_a100_sxm4"   # checked against the live list at launch
max_hours = 4.0                      # hard limit on the instance's life, launch to termination
expected_hours = 1.2                 # the estimate's expected figure (basis in a comment)
cap_usd = 10                         # refuse to launch past this total for the experiment
commands = [
  "uv run tinytools toolace-convert",
  "uv run tinytools sft-data --seeds 1",
  "uv run tinytools milestone0 --base-when-needed",
]
fetch = ["outputs/milestone0.txt", "outputs/milestone0-setup.json",
         "outputs/milestone0-Qwen2.5-*-replies.jsonl"]
setup_record = "outputs/milestone0-setup.json"   # optional: merged into run.json
```

(The block shows the shape; `experiments/milestone0.toml` is the file that runs.) The file
is the recipe a post prints: same commands, same settings, same commit. The parser
(`lambda_run.parse_experiment`) rejects unknown keys, a missing `post`, `expected_hours` above
`max_hours`, a name that makes the instance name longer than Lambda's 64 characters, and
fetch patterns that are absolute, contain `..`, or use characters outside `[A-Za-z0-9_.*?/-]`.
Keep fetch patterns to the files the commands write: a pattern like `milestone0-*.jsonl` also
matches the committed `milestone0-quick-*` Mac captures. `data/` is not in git, so an
experiment's commands rebuild what it needs on the instance.

**Checkpoint fetches.** A line of the job's output that is exactly `TINYTOOLS_FETCH_NOW` (a
command `echo TINYTOOLS_FETCH_NOW` between two others) makes the runner fetch what the run has
written so far, while the job goes on (`experiments/main.toml` does it after each seed pair).
A checkpoint never runs past the deadline (skipped with less than a minute left), and a failed
one is said and the run goes on. Each fetch first touches `.run/fetch-N` on the instance; a
later fetch skips a file an earlier one copied only if it has not changed since the marker of
the last fetch that completed (`find -cnewer`: the inode's change time, which a rename into
place updates too), so a file rewritten at the same size, or partly written when a checkpoint
copied it, is copied again; a failed fetch moves no marker. If the final fetch fails, what the
checkpoints copied is still recorded in `run.json` (`fetched`; `checkpoints` counts them).

## A run, step by step

```
scripts/lambda.sh estimate milestone0   # every type of its GPU, price, hours, cost, caps
scripts/lambda.sh run milestone0        # checks, then up -> setup -> run -> fetch -> down
scripts/lambda.sh list                  # must show nothing flagged "<- tinytools"
```

Before launching, `run` refuses (exit 2, nothing started) if: the working tree has
uncommitted changes to tracked files; the type isn't in Lambda's live list; no region has
capacity; the worst case is past the experiment's or the post's cap left; the author doesn't
approve; or an instance named `tinytools-*` is already up.

| step | what happens |
|---|---|
| up | launch one instance of the type, named `tinytools-<exp>-<stamp>` and tagged `tinytools-run=<run>-<random>` (if Lambda refuses the tag, a 4xx with error code `global/invalid-parameters` whose message names the `tags` field, launched again without it; any other refusal is final); the ledger gets a row at the worst-case cost *before* the launch call; wait until it is active (a 404 just after the launch means "not listed yet"; 20 minutes at most), then until SSH answers (10 minutes at most) |
| arm | start the instance's self-termination watchdog (rule 5) before anything else runs there: its script and the key over ssh stdin, then `nohup setsid python3 ~/.tinytools-selfterm/selfterm.py ...` in a session of its own. It checks the key with a `GET` of its own instance and writes `armed`; without `armed` within 2 minutes the run fails (status `failed: ... self-termination did not arm ...`) and the laptop terminates. Part of setup's 25 minutes. The watchdog's deadline is computed on the laptop just before the ssh command that starts it, and counted from the top of the watchdog's `main()` on a monotonic clock, so neither the copies, the arming's retries nor a clock step moves it later. **Until `self-termination armed` is printed, only the laptop can terminate the instance (see "What the instance's own termination does not cover"): stay with it until then** |
| setup | copy the repo at the recorded commit (`git archive`: tracked files only, minus what `.gitattributes` marks `export-ignore`; see "What the archive copies" below) with rsync; install uv if missing; `uv sync --frozen` (torch from the CUDA 12.6 index on Linux); print GPU, driver and versions; fail if torch can't see the GPU. Copying and the setup script together get 25 minutes (`SETUP_TIMEOUT_S`); past that the run fails and the instance is terminated |
| run | the commands, in order, stopping at the first that fails, detached on the instance (`nohup setsid`, so a dropped SSH connection doesn't stop them) under a remote `timeout`; `job.sh` touches `.run/start` first and exports `TINYTOOLS_DEADLINE_EPOCH`, the Unix time the remote `timeout` fires, for commands that can stop themselves in time (`milestone0 --deadline-epoch`). The laptop polls every 15 s (each poll also checks that `job.sh` is alive: one that died without an exit code ends the run; polls that fail for 10 minutes in a row, SSH gone, end the run), asks Lambda for the instance's status every 5 minutes (`unhealthy`, `preempted`, `terminated` or gone ends the run), streams the output to the terminal and `runs/<date>-<exp>/log.txt`, and keeps the Mac awake with `caffeinate -i -s` (in its own session, so Ctrl-C doesn't end it) |
| fetch | copy the `fetch` files **written during the run** (newer than `.run/start`) into `runs/<date>-<exp>/` (same relative paths), record each one's sha256 and size; patterns that matched nothing written are listed, and make `run` exit 1 even when every command succeeded. A committed file the commands didn't rewrite is not fetched; one a checkpoint already copied, unchanged since that fetch's marker, is not copied again. Fetching takes at most 7 minutes, and never the last 5 minutes before the hard limit (kept for terminating) |
| down | terminate through the API until Lambda reports the instance `terminated` or `preempted`: retried after every failure, not sent while Lambda says it can't (`actions.terminate.available` false, `vm-has-not-launched`, while it boots), re-sent every 60 s after a call that was accepted but didn't take. An id Lambda named in terminate's answer counts as seen, so a later 404 for it means it is gone. Up to 2 hours; if still not confirmed, the final check lists the account and, if this run's instance is still up, makes a second attempt of up to 2 hours (so up to 4 hours in all: **the laptop must stay awake and online throughout**); then exit 3 |

`down <id>` and `list` also work on their own, for recovery.

**What the archive copies.** Since 58a1b60, `.gitattributes` marks the folders under `runs/`
`export-ignore`, so `git archive` (and so the instance) skips them: every earlier run's
receipts and adapters stay on the laptop, and the copy is about 251 MB instead of 1.45 GB
(the first K = 3 launch timed out copying the larger one). The exception is what the
instance reads: post 10's start A, post 9's base-arm SFT seeds 1-3 and their manifest
(`rlstart.MANIFESTS["A"]`, `runs/2026-11-23-base-2/outputs/base/checkpoints.json`), whose
siblings are listed one by one, because an `export-ignore` directory hides everything
under it. Two consequences:

* A new run folder gets its own `runs/<date>-<exp> export-ignore` line when its receipts
  are committed, or the next launch copies it. An experiment that needs a committed
  run's files on the instance must take that path out of the list.
* `outputs/grpo/<run>` and `outputs/milestone1.json` are committed links into `runs/` (see
  "After a run"). On the instance they point nowhere, and a run that writes to one fails
  (`FileExistsError` when it makes the folder). Before rerunning an experiment whose
  outputs are such links, `git rm` those links and commit; relink after the fetch.

GitHub's "Download ZIP" honors `export-ignore` too, so a ZIP has no `runs/` and the links
in `outputs/` dangle. Clone instead (`git lfs install` first, for the adapters).

**The instance's own termination (rule 5).** The watchdog terminates the instance through
the API, whatever the laptop is doing, at the first of:

- **the deadline:** launch + `max_hours` - 2 minutes (`SELF_MARGIN_S`), after the laptop's
  last fetch window (which ends 5 minutes before the hard end), so the laptop goes first;
- **the end of the command list,** whatever its exit code (`.run/exit` written by
  `job.sh`, a failing command and the remote `timeout` included; or `job.sh`'s pid gone
  without one), plus a grace of 15 minutes (`SELF_GRACE_S` = 900 s), **and** only once the
  laptop's heartbeat is stale (below). The grace is longer than the laptop's worst path
  from `.run/exit` to its own terminate, every step at its own timeout
  (`laptop_worst_path_s()`, 844 s): the 5-minute checks just after a poll (an API call at
  its worst, 82 s with every 429 retry answered at once, about 262 s if Lambda answers 429s slowly; the watchdog check, 30 s), the 15 s sleep, a poll
  that times out (60 s), the sleep, the poll that sees the exit (60 s), stopping the job
  after a failure (20 + 30 s), the fetch (7 minutes at most), removing the key file (30 s),
  and the status read before terminate (82 s). A test sums it from the constants the code
  uses, so a longer timeout later can't outgrow the grace unnoticed;
- **the commands never starting** within setup's 25 minutes plus that grace.

**The laptop's heartbeat.** Every poll (and every watchdog check) touches
`~/tinytools/.run/laptop`; every fetch touches `.run/fetch-N`. While the newest is under 10
minutes old (`SELF_FRESH_S` = 600 s), the laptop is at work and the watchdog does not
terminate for the list's end, even past the grace: it waits until the heartbeat is 10
minutes old. The window is longer than the laptop's longest gap between heartbeats while SSH
answers (`laptop_heartbeat_gap_s()`, 532 s: the final fetch's 7 minutes, removing the key,
and the status read before terminate) plus one watchdog tick (tested the same way). Nothing
defers the deadline. A laptop that stops sends no more heartbeats, so the bill after the
list ends is still the grace, or 10 minutes after the laptop's last heartbeat if that is
later (a laptop that dies mid-fetch). Polls that fail (SSH gone) touch nothing: a laptop
that can't reach the instance counts as away.

It then sends terminate every 30 s until Lambda shows the instance ended. It looks at the
job and the clock every 15 s, and asks Lambda about its instance every 5 minutes, leaving
when the laptop has already terminated it. It ignores SIGTERM, SIGHUP and SIGINT; stopping
the job (`pkill -s`, the job's session) can't reach it; it asks (`sudo -n`, best effort) that
the OOM killer pass it over. The laptop checks it is alive every 5 minutes during the job and
says once, loudly, if it is gone (`THE INSTANCE'S SELF-TERMINATION WATCHDOG IS GONE`) or if
Lambda refuses its key (`LAMBDA REFUSES THE INSTANCE'S KEY`); the run goes on, terminated by the
laptop as always. Its log is `~/.tinytools-selfterm/log.txt` on the
instance; the cleanup copies its last lines into `runs/<date>-<exp>/log.txt`.

**The time limit.** `max_hours` bounds the instance's life from the launch request to
termination, so the worst-case cost is price x `max_hours` as long as Lambda accepts the
terminate. The commands must stop 10 minutes (`RESERVE_S`) before that, leaving time to stop,
fetch and terminate: the remote `timeout` fires 30 s before that deadline, and the laptop
stops waiting at the deadline whatever the instance is doing.

**Stopping the job.** `job.sh` runs in a session of its own (`setsid`), and GNU `timeout`
moves itself and the commands into a new process group, so signalling `job.sh`'s group
misses them. `stop` signals the whole session (`pkill -TERM -s`), waits up to 20 s, then
`pkill -KILL -s`, before anything is fetched. ssh is run with `-n` and no stdin except when a
script is sent, so it never reads the terminal.

## Watching a run

`run` streams everything to its own terminal; leave that one alone (Ctrl-C there stops the run,
fetches what exists and terminates). From a second terminal:

```
tail -f runs/*-<experiment>/log.txt               # the same stream; Ctrl-C here only stops watching
ssh ubuntu@<ip> 'tail -f tinytools/.run/log.txt'   # the live log on the instance
ssh ubuntu@<ip> nvidia-smi                         # GPU use and memory
scripts/lambda.sh list                             # the account's instances and their status
```

`<ip>` is printed by `run` as `active at <ip>`. The log on the instance holds every command's
stdout and stderr, progress lines included.

## How termination is guaranteed

The run is a `try` whose `finally` always stops the job, fetches (best effort), terminates,
records and lists. Each step is guarded: whatever one raises, the next still runs. Every
API failure, an `http.client` protocol error or a cut-off answer included, is an `ApiError`.
At the start of the cleanup, SIGINT, SIGTERM and SIGHUP are ignored until Lambda confirms
termination, so a second Ctrl-C can't cut it short. Each case below is a test against the
fake API (`tests/test_lambda_run.py`, `tests/test_lambda_spend.py`).

| what happens | what the runner does | status in run.json | exit |
|---|---|---|---|
| all commands succeed | fetch, terminate, confirm | `ok` | 0 |
| a command exits non-zero | later commands don't run; fetch, terminate | `failed: a command exited N` | 1 |
| setup fails, or anything raises | the exception is caught; fetch, terminate | `failed: <error>` | 1 |
| Ctrl-C (or SIGTERM / SIGHUP) | stop the remote job, fetch, terminate; further Ctrl-C ignored | `interrupted (...)` | 1 |
| the remote `timeout` fires | the job exits 124 (137 if `--kill-after` had to KILL); fetch, terminate | `time limit` | 1 |
| a command is SIGKILLed before the limit (the OOM killer) | exit 137 before the remote seconds have passed; fetch, terminate | `killed (SIGKILL, e.g. out of memory)` | 1 |
| the remote `timeout` doesn't fire | the laptop's deadline passes; stop the job, fetch, terminate | `time limit` | 1 |
| `job.sh` dies with no exit code | the next poll notices; stop what's left, fetch, terminate | `failed: ... ended without an exit code` | 1 |
| the instance turns `unhealthy`, `preempted` or is gone | the status check notices; terminate (a preempted one is already ended) | `failed: ... instance status is ...` | 1 |
| SSH never answers | after 10 minutes, terminate | `failed: ... SSH did not answer ...` | 1 |
| SSH stops answering mid-job | polls fail 10 minutes in a row: stop (best effort), fetch, terminate | `failed: ... stopped answering SSH ...` | 1 |
| setup takes over 25 minutes | the copy or the setup script is cut off; terminate | `failed: ... setup did not finish within 25 minutes ...` | 1 |
| the commands succeed but a `fetch` pattern matched nothing they wrote | fetch the rest, terminate; the patterns are named | `ok` (`not_found` lists them) | 1 |
| terminate called while it boots | wait until Lambda allows it, then terminate | as above | 1 |
| the launch is refused (4xx) | nothing started; no lookup; cost 0 | `failed: <error>` | 1 |
| the launch call fails (5xx) or its answer is lost, or Ctrl-C / SIGTERM / SIGHUP arrives during it | the launch counts as uncertain from before the request until a definite answer; list every ~10 s for 2 minutes, looking for the run's name or tag; terminate it if found; the final check looks once more | `failed: <error>` or `interrupted (...)` | 1; 3 if no list ever answered (charged the worst case) |
| the terminate call fails | retried until confirmed (a loud line after 20 failures) | - | - |
| the laptop stops mid-run (asleep, offline, `kill -9`, power), after `self-termination armed` | nothing on the laptop; the instance terminates itself 15 minutes after the command list ends (later only if the laptop's last heartbeat was within the last 10 minutes), or at launch + `max_hours` - 2 minutes, whichever is first. Files not fetched by a checkpoint are lost with it | what the laptop last wrote (e.g. `setup`), charged the worst case | - (the laptop didn't exit) |
| the laptop stops before `self-termination armed` (launch, waiting for active or SSH, the arm itself) | nothing terminates the instance: it bills until someone runs `down` (see below) | what the laptop last wrote, charged the worst case | - |
| the watchdog doesn't arm (key refused, no `python3`) | fail the run before the repo is copied; terminate from the laptop | `failed: ... self-termination did not arm ...` | 1 |
| Lambda refuses the instance's key mid-run (revoked, expired) | the watchdog marks `armed` `failed: key refused`; the laptop says `LAMBDA REFUSES THE INSTANCE'S KEY` once and goes on; it terminates as always | as without it (`self_termination.key_refused: true`) | as without it |
| termination isn't confirmed after 2 hours | `NOT CONFIRMED` printed; the final check lists, and if the instance is still up tries again for up to 2 more hours (keep the laptop awake); then the run is charged its worst case | `terminated: false` | 3 |

**The laptop itself stopping** (power loss, `kill -9`, the lid closed on battery, the network
gone for good) **after `self-termination armed` is printed** is covered by the instance's own
termination (above; tested by killing the laptop's runner with SIGKILL,
`tests/test_lambda_selfterm.py`, against the fake API only so far). The bill then runs to
about 15 minutes after the commands end (up to 10 minutes after the laptop's last heartbeat,
if that is later), or to `max_hours` - 2 minutes if they don't end. The ledger already holds
the run at its worst-case cost, so the caps stay honest. When back: `scripts/lambda.sh list`
(and `down <id>` if anything is up). Outputs not yet fetched by a checkpoint are lost with the
instance: an experiment that matters should `echo TINYTOOLS_FETCH_NOW` after each piece of
work.

**What the instance's own termination does not cover:**

- **The pre-arm window.** Nothing runs on the instance before the arm, so from the launch
  call until `self-termination armed` is printed only the laptop can terminate: the launch,
  waiting for `active` (up to 20 minutes), waiting for SSH (up to 10 minutes) and the arm
  itself (two ssh copies and up to 2 minutes for `armed`). A laptop that stops there leaves
  the instance billing with no limit until `down`. And an arm interrupted between the key's
  copy and the watchdog's start leaves the key in `~/.tinytools-selfterm/key` (mode 0600)
  until the instance is terminated (the cleanup removes it if the laptop gets that far).
- A watchdog that died (the laptop says so) together with a laptop that stopped.
- Lambda refusing the watchdog's key (the laptop says so) together with a laptop that
  stopped.
- Lambda refusing or losing the terminate.

**Operating rule: stay with the laptop, awake and online, until `self-termination armed`
appears** (a few minutes to about half an hour after `run` starts; it is printed in the
terminal and `runs/<date>-<exp>/log.txt`). After that a laptop that stops costs at most the
grace after the list ends, or 10 minutes after its last heartbeat if that is later (up to
~23 minutes; see the end of "The first real run"); before it, it can cost up to `max_hours`.

## The first real run

Post 10 ran this checklist before its first unattended run (`runs/2026-11-25-post10-killtest`,
on an A10); it is kept for a new account, a new key arrangement or a changed `selfterm.py`.
Before any unattended run in such a case, on the cheapest instance type, check each of these and fix this page (and `selfterm.py`) wherever reality
differs. Every check uses the key arrangement those runs will use: with sharing (as decided on
2026-11-24), `--share-laptop-key` on each `doctor` and `run`; with a separate key, no flag.

1. `scripts/lambda.sh doctor` passes with that arrangement: with `--share-laptop-key`, it
   reports `LAMBDA_INSTANCE_API_KEY: not set; --share-laptop-key`; with a separate key, it
   is set, differs from `LAMBDA_API_KEY`, and the API answers it.
2. `run` prints `self-termination armed on the instance (<key setting>, ...)`, naming
   `LAMBDA_API_KEY` when shared or `LAMBDA_INSTANCE_API_KEY` when separate.
3. On the instance, while it runs: `ls -la ~/.tinytools-selfterm` shows the directory mode
   `drwx------` (700) and **no `key` file**.
4. `ps -A -ww -o args` on the instance shows the `selfterm.py` command line with no key in it
   (and no key in any other process's line).
5. Lambda's real answers match what `selfterm.py` (and the fake) expect: `GET
   /instances/<id>` with the instance key answers 200 with `data.status` `active`; terminate
   answers 200; after termination, `GET /instances/<id>` answers 404 or `data.status`
   `terminated`. Read the watchdog's log (`~/.tinytools-selfterm/log.txt`, copied into the
   run's `log.txt` by the cleanup) for the HTTP codes it saw.
6. A kill test: an experiment whose only command is `sleep 60`, on the cheapest instance
   (`experiments/post10-killtest.toml`), run **with the key those runs will use** (with
   `--share-laptop-key` if they share; with `LAMBDA_INSTANCE_API_KEY` if not). Once `self-termination armed` is
   printed and the job runs, `kill -9` the runner (its pid, not Ctrl-C: no cleanup may run).
   The dashboard should show the instance terminated about the grace (15 minutes, plus up
   to a 15 s tick and up to one 5-minute check call, 82 s at its worst, about 262 s if Lambda answers 429s slowly) after the `sleep`
   ends; the watchdog's log says `the command list ended and the laptop has not terminated
   the instance`. Then `list` shows nothing up, and the ledger row is charged the worst case
   (the laptop didn't finish). Cost: about 20 minutes of the cheapest instance after setup
   (the experiment file budgets 0.7 h with boot and setup, `max_hours` 1.0).
7. The instance's key can terminate, not just read. Arming and `doctor` only prove it can
   read (`GET /instances`); a read-only key would arm, pass `doctor`, and fail only at the
   watchdog's terminate. The kill test (6) is what proves the key those runs use may terminate.
   (`doctor` has no cheap way to prove it without terminating something: Lambda's answer
   to a terminate of an id that doesn't exist, by a key without the right, is unknown, so
   it is left to the kill test.) With a separate key only: on an attended run (the laptop
   stays with it), delete the instance key in the dashboard mid-run and confirm the laptop
   prints `LAMBDA REFUSES THE INSTANCE'S KEY` once and still terminates the instance
   itself; then make a new instance key for the next run. **Skip this revocation check
   when sharing**: it would revoke the laptop's own key, and the laptop could then no
   longer terminate the instance.
8. `python3 --version` on the instance image is 3.8 or newer (`selfterm.py` runs under the
   image's own `python3`).
9. On a normal attended run, the watchdog's log (copied into the run's `log.txt`) shows no
   `terminating` line before the laptop's own terminate: the laptop went first, as the
   grace and the heartbeat intend.

The bound for a laptop that dies after `.run/exit` is its **last heartbeat** + 10 minutes
(`SELF_FRESH_S`) + one 15 s tick, or the grace if that is later, not "the grace after
exit": with a checkpoint fetch in flight at exit, the last heartbeat can land up to ~12
minutes after exit, so the instance can bill up to ~23 minutes after the list ends.

## The record

`runs/<date>-<exp>/run.json` (rewritten at each stage, so a crash leaves a partial one):
experiment, post, experiment file and its sha256, commit, commands; the self-termination
watchdog (`self_termination`: armed, which key setting, its deadline, grace, heartbeat window, key removed, and `key_refused` if Lambda refused its key mid-run);
instance id, name, tag,
type, region and the API's price at launch; `max_hours`, launch and end times, hours, cost
and how it was computed; status, whether termination was confirmed, the commands' exit code;
versions from setup (GPU, driver, CUDA build, torch, transformers, bfcl-eval, python, uv,
OS); seeds, determinism and dtype from the experiment's `setup_record`, and the whole
record; every fetched file's path, sha256 and size, and the patterns that matched nothing
written during the run.

`runs/ledger.csv`: one row per run (`run, experiment, post, commit, instance_type,
price_usd_per_hour, launched_at, ended_at, hours, cost_usd, status`; the status redacted
like every other line). The row is written at the worst-case cost before the launch call and
replaced with the measured cost (price x hours from launch request to confirmed termination)
once termination is confirmed. A launch that started nothing costs 0. `estimate` and `run`
subtract the experiment's rows from its cap and the post's rows from the $50 post cap.
Lambda's invoice is authoritative; the ledger is the runner's own count.

`runs/*/log.txt` is gitignored (timestamps, progress); `run.json`, the fetched captures and
`ledger.csv` are committed with the post's numbers.

## Determinism and reproducing a run

- CUDA runs set `torch.use_deterministic_algorithms(True)` and
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`; captures print both, and the dtype.
- Generation is the batched engine (`tinytools.engine`): the batch size is printed in
  Setup and recorded in every replies row, and items are sorted by prompt length, so a
  run's batches are fixed by the items and the batch size. Rounding in a forward pass
  can depend on the batch's shape, so a capture is reproduced at the same batch size.
  Sampled replies draw from per-reply generators (seed, item id, sample number), so
  their random numbers don't depend on the batch at all (`engine-check` measures how
  often a reply changes with the batch size anyway).
- Before trusting a new kind of run, run it twice and diff the captures. If they differ, the
  post publishes one frozen capture and says which numbers moved, by how much. Milestone 0
  runs one model's greedy dev pass twice in one process and prints which replies differ.
- Mac (fp32) and CUDA (bf16) numbers are never mixed in one comparison.

## Milestone 0's estimate

`experiments/milestone0.toml`'s hours come from this arithmetic: a Mac measurement of the
batched engine and reasoning about the A100, **not an A100 measurement**. Milestone 0
itself prints seconds per item and per training step, and records each model's batched
decode steps and seconds, from which the main run's estimate is redone.

**The instance** (the author, 2026-11-21): an A100, not an H100 (an H100 is more than
0.5-3B models need at these batch sizes); 80 GB if Lambda has one, for the 3B
full-fine-tune probe. `gpu_1x_a100_sxm4` is a 1x A100 SXM4 **40 GB** (tinyvlm ran on it
and torch reported A100-SXM4-40GB); no 1x A100 80 GB type name is known here without the
live API. `estimate` therefore lists every A100 type in Lambda's live list (memory from
Lambda's description, price, regions with capacity) above its usual lines: if a 1x A100
80 GB type has capacity, put its name in the experiment file before `run`. On 40 GB the
3B full fine-tune may not fit (bf16 weights, gradients and AdamW states are ~24 GB before
activations); the probe then prints "out of memory" for that row and carries on.

**Generation is batched** (`tinytools.engine`): 64 sequences per forward pass on CUDA, an
item's 8 samples in one batch (8 tasks x 8). A batch runs until its longest row stops, so
its cost is decode steps (the longest reply) x seconds per step, and short replies wait.
Batches per model:

| pass | items | batches of 64 rows |
|---|---|---|
| our dev tasks, greedy | 200 | 4 |
| our dev tasks, 8 samples at T=1 | 200 x 8 | 25 (8 tasks each) |
| BFCL dev slice, greedy | 40 / 20 / 20 / 20 / 24 | 5 (one per category) |
| the repeat model's second greedy pass (1.5B instruct) | 200 | 4 |
| total | | 34 (38 for 1.5B instruct) |

**Steps per batch: every batch is assumed to run to the 512-token cap.** On the Mac
(`outputs/engine-check.txt`, 0.5B instruct, batches of 8) a batch's longest reply set its
length and only 34-48% of row-steps produced a counted token; with 64 rows per batch the
longest is often a reply that runs to the cap (T=1 samples, and BFCL replies, do), and a
base model's replies always do. So the cap is the bound, not a typical case: an instruct
model will usually take less. A base model costs the same as an instruct one here
(every batch runs to the cap either way), where one at a time it cost ~5.6x.

**Step time: 35 ms per batched decode step, assumed, 70 ms as the pessimistic case.**
One at a time, a 0.5-3B model's decode step is bound by kernel launches and Python
overhead (the H100 estimate assumed 15-30 ms). At 64 rows a step also reads the weights
(3-6 GB in bf16 for 1.5B-3B, ~2-4 ms at the A100's ~1.5 TB/s) and the KV cache (64 rows
x ~2k tokens x ~29-37 KB per token for 1.5B-3B, ~2.5-3 ms), and the sampler adds an
integer cumulative sum over 64 x 152k probabilities and one host sync. The Mac shows why
not to take a batch's step as free: there a padded batch's step grows with every row
(16 rows: 53 ms unpadded, 130 ms padded), so batching sped generation up only 1.2x
(`engine-check`); on the A100 the per-row cost is a small share of the step. Prefill (64
prompts of ~0.4-2k tokens) is ~1-2 s a batch, included in the ~1 minute per model
allowed for loading.

| scope (`--base-when-needed`) | decode steps | 35 ms/step | 70 ms/step |
|---|---|---|---|
| an instruct model qualifies (1.5B, 3B and 0.5B instruct scored) | 54,272 | 1.0 h | 1.5 h |
| base 1.5B needed | 71,680 | 1.2 h | 1.9 h |
| both base models needed | 89,088 | 1.4 h | 2.2 h |

Each includes ~24 minutes of boot, `uv sync`, data preparation, model downloads and
loads, the training-step probe, fetch and termination, and ~1 minute per model of loading
and prefill. `expected_hours = 1.2` is the middle row at 35 ms/step; even the worst row
at 70 ms/step fits `max_hours = 4`. The worst case is 4 h x the live price; with
`cap_usd = 10`, `estimate` refuses above $2.50/h ($7.96 at $1.99/h).

The deadline logic stays as a guard. Before each model `milestone0` estimates its time
conservatively from what was measured so far: a model of the same kind at the slowest
measured seconds per item-pass; the first base model as its batches (`batch_count`) each
running to the 512-token cap at the slowest measured seconds per greedy decode step, plus
loading; x 1.5, and 2 minutes kept for writing. A model that can't finish is not started:
the rule section is printed from what was measured, with the verdict "incomplete" if the
rule reaches the unscored model, and `milestone0` exits 1 (so `run` exits 1, with every
file fetched). SIGTERM (the time limit, or the run stopped) does the same with whatever
was measured, and exits 143. The training probe is not started with under 10 minutes
left. The next step is then the author's.

The earlier H100 estimate (one item at a time, 15-30 ms per step, 3.1 h expected, $20 cap)
is replaced by this one.

## The model rule Milestone 0 prints

A candidate qualifies when all four hold (`tinytools.milestone0`; the author's decision of
2026-11-21 after the review found the three-part rule could pick a model with no right call):

- (a) our dev tasks, greedy, right by execution match: at most 70% (all 200 tasks);
- (b) BFCL dev slice, call categories, right: at most 80%;
- (c) mixed groups (some of 8 samples at T=1 right, some wrong): at least 10% of the dev
  tasks that need a call (choose+fill and tricky arguments: 160 of the 200);
- (d) greedy right by execution match: at least 20% of the dev tasks that need a call.

(c) and (d) leave out the 40 "no tool fits" tasks, where declining is right, so a model that
never makes a right call can't qualify. The capture prints every criterion for every model
with its count, denominator, threshold and met / not met, and the verdict and its sentence
are built from those numbers.

## When something goes wrong

| symptom | cause and fix |
|---|---|
| no capacity for the type | Lambda is out of that GPU; `estimate` shows availability; wait or pick another type, and re-approve the estimate |
| torch says no CUDA | wrong wheel; Linux must take torch from the cu126 index (see `pyproject.toml`); setup fails and the instance is terminated |
| SSH never answers | key not in the agent, or registered from another machine (`doctor` checks both); the runner gives up after 10 minutes and terminates |
| `doctor`: "redirects to ..." | Lambda's API moved; if the `Location` is Lambda's, set `LAMBDA_API_URL` to its base |
| exit 3 / `NOT CONFIRMED` | `scripts/lambda.sh list`, `down <id>`; if that fails too, the dashboard, then find out why |
| laptop slept or lost network mid-run | after `self-termination armed`: the instance terminates itself 15 minutes after the commands end, or 10 minutes after the laptop's last heartbeat if that is later (about 23 minutes in the worst case, a checkpoint fetch in flight at the end), or at `max_hours` - 2 minutes; before it: nothing terminates it. When back, `list` (and `down <id>` if it is still up); unfetched outputs past the last checkpoint are gone |
| `run` refused: `LAMBDA_INSTANCE_API_KEY is not set` | make a second API key in the dashboard and set it in `lambda.env`; or pass `--share-laptop-key` (any run; rotate the laptop key after the post's runs; rule 5) |
| `self-termination did not arm` | the key the instance gets is refused (`doctor` checks `LAMBDA_INSTANCE_API_KEY`), or the image has no `python3`; nothing ran, the laptop terminated |
| `SELF-TERMINATION WATCHDOG IS GONE` | the run goes on; only the laptop can terminate now: keep it awake until the run ends |
| `LAMBDA REFUSES THE INSTANCE'S KEY` | the instance key was revoked or expired mid-run; the run goes on and the laptop terminates as always: keep it awake until the run ends; then make a new instance key before the next run |
| run finished but `list` shows an instance | terminate it by hand (`down <id>`), then find out why `down` didn't |

## Post 11's runs

Post 11 launched 18 times (`runs/ledger.csv`, post 11's rows): 17 for the experiment itself
(Milestone 1 in three attempts, then the four experiments of each of three seeds, one seed 1
control relaunch and seed 2's rescore), 13 of them `ok`, $78.22 in all as `ep-report` sums
them (its Cost section); and one for the turn-cost follow-up (`followup-turncost-seed1-turnpen`,
`ok`, $7.35), which `ep-report` leaves out of the post's total. The four that aren't `ok`:
Milestone 1's first two attempts (out of memory; the second's items (0)-(3) are reused by the
third, below), seed 1's first control launch (setup timed out copying the repo) and seed 2's
`sft` run (the laptop runner was killed while the instance scored, so its scores were lost and
`post11-seed2-sft-rescore` scored the same adapters again). The runner's cap for post 11 is
$145 (`lambda_run.POST_CAPS_USD`: $100 for the experiment plus the follow-up's $45).

**What the instance reads.** `.gitattributes` marks all of `runs/` `export-ignore` (19a97f0),
so no post 11 experiment reads a run folder on the instance. What a later run needs from an
earlier one is committed under `inputs/post11/` instead (`inputs/post11/README.md`): each
seed's SFT-success E/2 adapter for SFT->RL, and seed 2's five SFT models for the rescore. The
start adapter (`outputs/warmup/F1F2-firstmove-seed1-low/dose-003/`) is in the archive through
Git LFS. One exception: `post11-milestone1` resumes from its second attempt
(`--resume-from runs/2026-12-11-post11-milestone1-2`), so `.gitattributes` unsets
`export-ignore` for that folder's `outputs/` alone (the folder, `outputs/` and everything under
it, since an `export-ignore` directory hides its subtree); that adds about 200 MB to every
post 11 archive, mostly its two 74 MB lr-run adapters.

**Links into `runs/`.** `scripts/gather_post11.sh` links each run's
`outputs/{epgrpo,epsft,epscore}/<label>` into `outputs/` so `ep-report` and `figures11` read
all twelve experiments in one place. Unlike post 10's links, these are not committed
(`.gitignore` lists the three folders): run the script after cloning. For a rerun, edit its
`RUNS` list to your run folders first.

## After a run

1. `list` shows nothing flagged, and `run` exited 0 or 1 (never 3).
2. Read the capture. Make what the post uses visible under `outputs/` by linking it, not
   copying it: post 10's runs are relative links, `outputs/grpo/A-rl-seed1 ->
   ../../runs/2026-11-25-post10-seed1-2/outputs/grpo/A-rl-seed1` (made with `ln -s`), so the
   receipt exists once (post 9's captures were copied into `outputs/`, before this). If `outputs/<dir>/<run>`
   is already a link to an earlier run (a rerun), repoint it (`ln -sfn`) at the new
   `runs/<date>-<exp>/` folder. Commit the links with `run.json`, `runs/ledger.csv` and an
   `export-ignore` line for the new run folder in `.gitattributes` (not the log, not
   `lambda.env`).
3. If the numbers go into a post, the post's recipe quotes the experiment file and the commit.
