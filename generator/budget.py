"""Wall-clock watchdog for a CLI worker and all of its subprocesses."""
from datetime import datetime, timezone
import os
import signal
import subprocess


def without_deadline(arguments):
    result = []
    values = iter(arguments)
    for value in values:
        if value == '--deadline':
            next(values)
        elif not value.startswith('--deadline='):
            result.append(value)
    return result


def parse_deadline(value):
    deadline = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if deadline.tzinfo is None:
        raise ValueError('Deadline needs a timezone, e.g. 2026-12-13T10:30:00+03:00')
    return deadline.astimezone(timezone.utc)


def supervise(command, value, grace_seconds=10):
    deadline = parse_deadline(value)
    if deadline <= datetime.now(timezone.utc):
        raise ValueError('Deadline has already passed; no worker started')
    process = subprocess.Popen(command, start_new_session=True)
    try:
        while process.poll() is None:
            remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, 0)
            try:
                return process.wait(timeout=min(remaining, 1))
            except subprocess.TimeoutExpired:
                continue
        return process.returncode
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            pass
        # A loader child can outlive its parent. Terminate the whole isolated group.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        return 124
