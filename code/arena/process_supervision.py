"""Bounded local subprocesses with an opportunity for orderly cleanup.

Only the launched process is signalled first. Its SIGTERM handler may stop
resources it owns, including processes in separate sessions. If it cannot exit
within the grace period, its process group is killed. Separate sessions require
the caller's explicit resource-manifest cleanup; this helper cannot discover
their ownership safely.
"""
import math
import os
import signal
import subprocess


def _stop(process, grace_seconds):
    details = {
        "pid": process.pid,
        "graceful_shutdown": False,
        "forced_group_kill": False,
        "pipe_drain_timed_out": False,
    }
    try:
        process.terminate()
    except ProcessLookupError:
        pass
    try:
        output, errors = process.communicate(timeout=grace_seconds)
        details["graceful_shutdown"] = True
    except subprocess.TimeoutExpired:
        details["forced_group_kill"] = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            output, errors = process.communicate(timeout=5)
        except subprocess.TimeoutExpired as exc:
            # An independently sessioned descendant may retain a pipe. Do not
            # block forever or infer ownership of that descendant.
            output, errors = exc.output, exc.stderr
            details["pipe_drain_timed_out"] = True
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
            process.wait(timeout=5)
    details["returncode"] = process.returncode
    return output, errors, details


def run_bounded(command, *, env=None, stdout=None, stderr=None, timeout,
                grace_seconds=90):
    """Run a local process; preserve CompletedProcess/TimeoutExpired semantics.

    TimeoutExpired.supervision describes the attempted shutdown. A process
    that exits cleanly after SIGTERM still exceeded the declared timeout and
    raises TimeoutExpired. No shell is used and no environment is logged.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if not math.isfinite(grace_seconds) or grace_seconds < 0:
        raise ValueError("grace_seconds must be finite and nonnegative")
    process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr,
                               start_new_session=True)
    try:
        output, errors = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as cause:
        output, errors, details = _stop(process, grace_seconds)
        exc = subprocess.TimeoutExpired(command, timeout, output=output, stderr=errors)
        exc.supervision = details
        raise exc from cause
    except BaseException:
        _stop(process, grace_seconds)
        raise
    return subprocess.CompletedProcess(command, process.returncode, output, errors)
