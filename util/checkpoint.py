"""Bounded checkpoint slots with atomic replacement and local disk fallback."""

import errno
import hashlib
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch


_LEGACY_FULL_CHECKPOINTS = frozenset({'ckpt.pth', 'ckpt_E.pth'})
_EPOCH_CHECKPOINT_RE = re.compile(r'^ckpt_\d+\.pth$')


def cleanup_legacy_checkpoints(logdir):
    removed = []
    if not os.path.isdir(logdir):
        return removed
    for filename in os.listdir(logdir):
        if filename in _LEGACY_FULL_CHECKPOINTS or _EPOCH_CHECKPOINT_RE.fullmatch(filename):
            path = os.path.join(logdir, filename)
            if os.path.isfile(path):
                os.remove(path)
                removed.append(path)
    return removed


def is_storage_error(error):
    """Also recognize the serialization exception wrapping a failed write."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT, errno.EIO):
            return True
        if isinstance(error, RuntimeError) and 'file write failed' in str(error):
            return True
        error = error.__cause__ or error.__context__
    return False


def checkpoint_fallback_dir(logdir):
    # Keep independent experiments separate, even if their session names match.
    identity = hashlib.sha256(os.path.abspath(logdir).encode()).hexdigest()[:16]
    root = os.environ.get('MOBILEMAMBA_CHECKPOINT_FALLBACK_ROOT', '/tmp/mobilemamba_checkpoints')
    return Path(root) / identity / Path(logdir).name


def _warn(message):
    print(f'[checkpoint] WARNING: {message}', file=sys.stderr, flush=True)


def _atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # There is one writer (global rank zero) per run. A fixed scratch slot is
    # reused after interruption instead of accumulating multi-GB temporary files.
    temporary = path.with_name('.' + path.name + '.tmp')
    try:
        with open(temporary, 'wb') as stream:
            write(stream)
            stream.flush()
            # Use the master's clock on both filesystems so a leftover local
            # copy can never replace a more recently committed shared slot.
            stamp = time.time_ns()
            os.utime(stream.fileno(), ns=(stamp, stamp))
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError as error:
            if not is_storage_error(error):
                raise
            _warn(f'Could not remove temporary file {temporary}: {error}')


def _copy_to(source, destination):
    with open(source, 'rb') as stream:
        _atomic_write(destination, lambda output: shutil.copyfileobj(stream, output, 8 * 1024 * 1024))


def _remove_fallback(path):
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        if not is_storage_error(error):
            raise
        _warn(f'Could not remove redundant local copy {path}: {error}')


def save_checkpoint_slots(logdir, checkpoint_info, *, is_best, is_best_ema, fallback_dir=None):
    """Save latest/full and best/weights only; return each slot's actual location.

    Local copies are emergency storage on the master node, not shared storage.
    Failed best saves are retried even when subsequent epochs are not new bests.
    Unrelated serialization/programming errors still propagate.
    """
    primary = Path(logdir)
    fallback = Path(fallback_dir) if fallback_dir is not None else checkpoint_fallback_dir(logdir)
    if os.path.abspath(primary) == os.path.abspath(fallback):
        raise ValueError('Checkpoint fallback must differ from the primary directory')
    updates = {'latest_ckpt.pth': checkpoint_info}
    if is_best:
        updates['net.pth'] = checkpoint_info['net']
    if is_best_ema and checkpoint_info.get('net_E') is not None:
        updates['net_E.pth'] = checkpoint_info['net_E']
    locations = {}
    # Save best weights before latest so a serialized recorder does not get ahead
    # of successfully saved best weights under ordinary successful I/O.
    for name in ('net.pth', 'net_E.pth', 'latest_ckpt.pth'):
        destination, local = primary / name, fallback / name
        if name not in updates and not local.is_file():
            continue
        try:
            if (name not in updates and destination.is_file()
                    and local.stat().st_mtime_ns <= destination.stat().st_mtime_ns):
                _remove_fallback(local)
                continue
            if name in updates:
                _atomic_write(destination, lambda stream: torch.save(updates[name], stream))
            else:
                # An earlier best exists only on the local disk; retain its exact
                # weights rather than substituting the current, worse model.
                _copy_to(local, destination)
            locations[name] = str(destination)
            if local.is_file():
                _remove_fallback(local)
                _warn(f'Restored shared checkpoint {destination}')
        except (OSError, RuntimeError) as error:
            if not is_storage_error(error):
                raise
            if name in updates:
                try:
                    _atomic_write(local, lambda stream: torch.save(updates[name], stream))
                except (OSError, RuntimeError) as local_error:
                    if not is_storage_error(local_error):
                        raise
                    _warn(f'BOTH DISKS FAILED for {name}; this update was NOT saved. '
                          f'Previous files retained. Shared: {error}; local: {local_error}')
                    continue
            locations[name] = str(local)
            _warn(f'Shared checkpoint write failed ({error}); saved/pending at {local}. '
                  'Training continues. Preserve this master-node directory before stopping '
                  'the job; shared storage will be retried at the next save.')
    # Do not remove old recovery copies before a new shared latest is safe.
    if locations.get('latest_ckpt.pth') == str(primary / 'latest_ckpt.pth'):
        try:
            cleanup_legacy_checkpoints(logdir)
        except OSError as error:
            if not is_storage_error(error):
                raise
            _warn(f'Legacy checkpoint cleanup failed: {error}')
    return locations
