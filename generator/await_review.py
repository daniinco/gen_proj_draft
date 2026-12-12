"""Wait for a complete human CSV, freeze it, select settings and finish generation."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from budget import parse_deadline, supervise
from common import atomic_bytes, lock, read_json, sha256, write_json
from comparison import final_comparison, load_comparison_selection, select_comparison
from h1 import read_ratings
from review import import_ratings, verify


def status(inbox, state, **details):
    value = dict(status=state, **details)
    path = inbox / 'processing_status.json'
    if not path.exists() or read_json(path) != value:
        write_json(path, value)
        print(value, flush=True)


def capture_submission(root, review, inbox, expected_sha256=None):
    """Validate an immutable snapshot, never a CSV still being uploaded."""
    key, _ = verify(root, review)
    source = inbox / 'ratings.csv'
    snapshot = review / 'private/submitted_ratings.csv'
    data = source.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError('Upload changed during validation; it will be checked again')
    temporary = review / 'private/pending_ratings.csv'
    atomic_bytes(temporary, data)
    read_ratings(temporary, {row['review_id'] for row in key})
    if snapshot.exists() and snapshot.read_bytes() != data:
        raise ValueError('Ratings have already been accepted; replacing them needs a new experiment')
    atomic_bytes(snapshot, data)
    return snapshot


def gpu_idle(device):
    if not device.startswith('cuda'):
        return True
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not gpu.startswith('GPU-') or ',' in gpu:
        raise ValueError('Automatic continuation requires one explicit GPU UUID in CUDA_VISIBLE_DEVICES')
    output = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True)
    return gpu not in {line.strip() for line in output.splitlines()}


def run_worker(args):
    root, review, inbox = args.comparison.resolve(), args.review.resolve(), args.inbox.resolve()
    inbox.mkdir(parents=True, exist_ok=True)
    deadline = parse_deadline(args.deadline)
    previous_hash = None
    rejected_hash = None
    try:
        while datetime.now(timezone.utc) < deadline:
            upstream = getattr(args, 'upstream_exit', None)
            if upstream is not None and upstream.exists() and int(upstream.read_text().strip()) != 0:
                status(inbox, 'upstream_failed')
                return 1
            if (not (root / 'refit.json').exists() or not (review / 'review.json').exists() or
                    (upstream is not None and not upstream.exists())):
                status(inbox, 'waiting_for_training_and_review_pack')
                time.sleep(args.poll_seconds)
                continue
            accepted = review / 'private/submitted_ratings.csv'
            if not (root / 'selection.json').exists():
                source = inbox / 'ratings.csv'
                if not source.exists():
                    status(inbox, 'waiting_for_ratings_csv')
                    time.sleep(args.poll_seconds)
                    continue
                try:
                    digest = sha256(source)
                except FileNotFoundError:
                    continue
                if digest != previous_hash:
                    previous_hash = digest
                    status(inbox, 'waiting_for_upload_to_settle')
                    time.sleep(args.poll_seconds)
                    continue
                if digest == rejected_hash:
                    time.sleep(args.poll_seconds)
                    continue
                try:
                    accepted = capture_submission(root, review, inbox, digest)
                except FileNotFoundError:
                    continue
                except (ValueError, KeyError, UnicodeError, csv.Error) as error:
                    rejected_hash = digest
                    atomic_bytes(inbox / 'VALIDATION_ERROR.txt', (
                        'Файл пока не принят. Нужен полный ratings.csv с оценками всех изображений.\n'
                        'Исправьте CSV и загрузите его снова под именем ratings.csv.\n'
                        f'Подробности: {error}\n').encode())
                    status(inbox, 'invalid_ratings', error_type=type(error).__name__)
                    continue
                status(inbox, 'importing_ratings')
                import_ratings(root, review, accepted)
                select_comparison(root)
                atomic_bytes(inbox / 'ACCEPTED.txt', (
                    'Оценки приняты. Настройки зафиксированы; генерация продолжится автоматически.\n'
                    'Повторно загружать или менять CSV не нужно.\n').encode())
                if (inbox / 'VALIDATION_ERROR.txt').exists():
                    (inbox / 'VALIDATION_ERROR.txt').unlink()
            else:
                load_comparison_selection(root)
            if not gpu_idle(args.device):
                status(inbox, 'waiting_for_gpu')
                time.sleep(args.poll_seconds)
                continue
            status(inbox, 'generating_final_images')
            final_comparison(root, args.device)
            status(inbox, 'complete', handoff=str(root / 'handoff.json'))
            atomic_bytes(inbox / 'FINISHED.txt', 'Финальные изображения всех методов готовы.\n'.encode())
            return 0
        status(inbox, 'deadline_reached')
        return 124
    except KeyboardInterrupt:
        status(inbox, 'deadline_or_interrupt')
        return 124
    except Exception as error:
        status(inbox, 'failed', error_type=type(error).__name__)
        raise


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--inbox', type=Path, required=True)
    parser.add_argument('--deadline', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--upstream-exit', type=Path)
    parser.add_argument('--poll-seconds', type=float, default=10)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.poll_seconds <= 0:
        parser.error('--poll-seconds must be positive')
    if not args.worker:
        return supervise([sys.executable, '-u', str(Path(__file__).resolve()), *argv, '--worker'], args.deadline)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    with lock(args.inbox / '.watcher'):
        return run_worker(args)


if __name__ == '__main__':
    raise SystemExit(main())
