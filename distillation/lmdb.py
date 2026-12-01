"""LMDB dataset adapter for LightlyTrain's image pretraining protocol.

The MobileMamba repository stores ImageNet records as pickled
``(encoded_image_bytes, label)`` tuples under ``train.lmdb``/``val.lmdb``.
LightlyTrain's built-in path dataset expects ordinary image files, while its
internal dataset hook expects a ``DatasetItem`` containing transformed views.
This adapter bridges those two contracts without extracting the JPEGs.
"""

from __future__ import annotations

import io
import os
import os.path as osp
import pickle
from pathlib import Path
from typing import Any

import lmdb
import numpy as np
from PIL import Image, ImageFile
from torch import Tensor
from torch.utils.data import Dataset

from lightly_train.types import DatasetItem, Transform

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _has_lmdb_metadata(path: Path, *, subdir: bool) -> bool:
    """Probe an LMDB environment for this adapter's metadata keys."""

    env: lmdb.Environment | None = None
    try:
        env = lmdb.open(
            str(path),
            subdir=subdir,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with env.begin(write=False) as txn:
            return (
                txn.get(b"__len__") is not None
                and txn.get(b"__keys__") is not None
            )
    except (lmdb.Error, OSError, ValueError):
        return False
    finally:
        if env is not None:
            env.close()


def _is_lmdb_subdir(path: Path) -> bool:
    """Return whether *path* looks like an LMDB directory environment.

    ``folder2lmdb`` creates a directory environment containing ``data.mdb``
    and ``lock.mdb``.  Looking for those files lets callers pass a directory
    environment directly even when it does not happen to be named
    ``*.lmdb`` (for example, ``/data/imagenet_train``).  The metadata probe is
    intentional: a normal image root can contain files with those names, and
    should still be treated as a container searched for ``<split>.lmdb``.
    """

    if not path.is_dir() or not (
        (path / "data.mdb").is_file() or (path / "lock.mdb").exists()
    ):
        return False

    return _has_lmdb_metadata(path, subdir=True)


def is_lmdb_environment(path: str | os.PathLike[str]) -> bool:
    """Return whether *path* is a usable native ImageFolderLMDB environment.

    The helper is intentionally conservative for directories without an
    ``.lmdb`` suffix: it requires the ``__len__``/``__keys__`` metadata used by
    this repository.  It is suitable for a runner's ``auto`` backend choice;
    malformed paths can still be passed explicitly with ``--data-format lmdb``
    to receive the detailed constructor error.
    """

    path_obj = Path(path).expanduser().resolve()
    if not path_obj.exists():
        return False
    if path_obj.is_dir():
        if path_obj.name.lower().endswith(".lmdb"):
            return True
        return _is_lmdb_subdir(path_obj)
    if path_obj.is_file():
        # Ordinary ImageFolder files should not trigger auto LMDB mode merely
        # because they are readable.  A metadata probe still supports mounted
        # single-file environments whose name is not ``*.lmdb``.
        return _has_lmdb_metadata(path_obj, subdir=False)
    return False


def _resolve_db_path(
    root: str | os.PathLike[str], split: str
) -> tuple[Path, str]:
    """Resolve a dataset root or a direct LMDB path.

    Both LMDB forms are supported:

    * a regular single-file environment (``train.lmdb``), and
    * a directory environment (usually containing ``data.mdb``).

    A directory which is not itself an LMDB environment is interpreted as a
    dataset root and searched for ``<split>.lmdb``.
    """

    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"LMDB path does not exist: {root_path}")

    # A regular file is a valid LMDB environment regardless of its suffix.
    # This is useful for mounted/renamed files and still gives a clear metadata
    # error below if a non-LMDB file is accidentally supplied.
    if root_path.is_file():
        return root_path, root_path.stem

    if root_path.is_dir() and (
        _is_lmdb_subdir(root_path) or root_path.name.lower().endswith(".lmdb")
    ):
        return root_path, root_path.stem

    if not root_path.is_dir():
        raise FileNotFoundError(f"LMDB path is not a file or directory: {root_path}")

    db_path = root_path / f"{split}.lmdb"
    if not db_path.exists():
        raise FileNotFoundError(
            f"LMDB file/directory not found: {db_path} (root: {root_path})"
        )
    if not db_path.is_file() and not db_path.is_dir():
        raise FileNotFoundError(f"LMDB path is not a file or directory: {db_path}")
    return db_path, str(split)


class MobileMambaImageFolderLMDB(Dataset[DatasetItem]):
    """Read the repository's ImageFolderLMDB records as Lightly views.

    Args:
        root: Directory containing ``train.lmdb``/``val.lmdb`` or a direct
            LMDB file/directory path. Directory environments are also accepted
            when they do not use the ``*.lmdb`` suffix.
        transform: A resolved Lightly method transform. It receives
            ``{"image": HWC uint8 ndarray}`` and returns a list of view dicts.
        split: Split to read when ``root`` is a directory. Distillation uses
            the training split.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        transform: Transform,
        *,
        split: str = "train",
    ) -> None:
        super().__init__()
        self.db_path, self.split = _resolve_db_path(root, str(split))

        self.transform = transform
        self.env: lmdb.Environment | None = None
        self.txn: lmdb.Transaction | None = None
        self._env_pid: int | None = None

        # Read metadata once in the parent process. Each DataLoader worker
        # opens its own read-only environment lazily in _init_db().
        metadata_env = lmdb.open(
            str(self.db_path),
            subdir=osp.isdir(self.db_path),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        try:
            with metadata_env.begin(write=False) as txn:
                length_raw = txn.get(b"__len__")
                keys_raw = txn.get(b"__keys__")
                if length_raw is None or keys_raw is None:
                    raise ValueError(
                        f"LMDB is missing __len__/__keys__ metadata: {self.db_path}"
                    )
                self.length = int(pickle.loads(length_raw))
                self.keys = pickle.loads(keys_raw)
        finally:
            metadata_env.close()

        if self.length <= 0 or len(self.keys) < self.length:
            raise ValueError(
                f"Invalid LMDB metadata for {self.db_path}: "
                f"length={self.length}, keys={len(self.keys)}"
            )

    @property
    def identifier(self) -> str:
        """Stable identifier used by Lightly's cache/logging helpers."""

        return f"lmdb:{self.db_path}:{self.split}:{self.length}"

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(path={str(self.db_path)!r}, "
            f"split={self.split!r}, length={self.length})"
        )

    def _close_db(self) -> None:
        """Close the process-local transaction/environment, if any."""

        txn = self.txn
        self.txn = None
        if txn is not None:
            try:
                txn.abort()
            except Exception:
                # During interpreter teardown (or after an inherited forked
                # handle has already been invalidated), abort can fail.  The
                # references are cleared regardless, which is sufficient for
                # the next lazy open.
                pass

        env = self.env
        self.env = None
        self._env_pid = None
        if env is not None:
            try:
                env.close()
            except Exception:
                pass

    def _init_db(self) -> None:
        # A Dataset may be accessed once in the parent before a DataLoader is
        # forked.  Never reuse that parent's LMDB handles in a child process;
        # LMDB transactions/environments are process-local.
        pid = os.getpid()
        if self.txn is not None and self._env_pid == pid:
            return
        if self.txn is not None or self.env is not None:
            self._close_db()
        self.env = lmdb.open(
            str(self.db_path),
            subdir=osp.isdir(self.db_path),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        self.txn = self.env.begin(write=False)
        self._env_pid = pid

    def __getstate__(self) -> dict[str, Any]:
        # lmdb.Environment/Transaction objects must not be inherited by
        # forked/spawned workers. The metadata and transform are pickle-safe.
        state = self.__dict__.copy()
        state["env"] = None
        state["txn"] = None
        state["_env_pid"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        # Keep old pickles (created before _env_pid was introduced) usable.
        if not hasattr(self, "_env_pid"):
            self._env_pid = None

    def close(self) -> None:
        """Close the worker-local LMDB handle.

        DataLoader workers normally release the handle at process exit, but a
        public close method is useful for long-lived processes and tests.
        """

        self._close_db()

    def __del__(self) -> None:
        # Avoid raising from garbage collection during interpreter shutdown.
        try:
            self._close_db()
        except Exception:
            pass

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int | tuple[int, int]) -> DatasetItem:
        # The multi-resolution Lightly extension supplies ``(source_index,
        # resolution)`` tuples from a batch sampler.  Keeping the resolution
        # out of the returned DatasetItem avoids changing Lightly's collate
        # contract; it is consumed only by the transform dispatcher.
        resolution: int | None = None
        if isinstance(index, tuple):
            if len(index) != 2:
                raise ValueError(f"invalid LMDB sampler index: {index!r}")
            index, resolution = int(index[0]), int(index[1])
        if index < 0:
            index += self.length
        if index < 0 or index >= self.length:
            raise IndexError(index)
        if self.txn is None or self._env_pid != os.getpid():
            self._init_db()
        assert self.txn is not None
        payload = self.txn.get(self.keys[index])
        if payload is None:
            raise KeyError(f"LMDB key {self.keys[index]!r} is missing")
        record = pickle.loads(payload)
        if not isinstance(record, tuple) or len(record) != 2:
            raise TypeError(
                f"Unexpected LMDB record at index {index}: {type(record)!r}"
            )
        image_bytes, _label = record
        if not isinstance(image_bytes, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"Unexpected image payload at index {index}: "
                f"{type(image_bytes)!r}"
            )

        with Image.open(io.BytesIO(bytes(image_bytes))) as image_file:
            image = np.asarray(image_file.convert("RGB"), dtype=np.uint8).copy()
        transform_input: dict[str, Any] = {"image": image}
        if resolution is not None:
            transform_input["_resolution"] = resolution
        transformed = self.transform(transform_input)  # type: ignore[arg-type]
        views: list[Tensor] = []
        for view in transformed:
            view_image = view.get("image")
            if not isinstance(view_image, Tensor):
                raise TypeError(
                    "Lightly transform must return tensor image views, got "
                    f"{type(view_image)!r}"
                )
            views.append(view_image)
        if not views:
            raise RuntimeError(f"Lightly transform returned no views for index {index}")
        return {
            "filename": f"lmdb://{self.split}/{index}",
            "views": views,
        }


__all__ = ["MobileMambaImageFolderLMDB", "is_lmdb_environment"]
