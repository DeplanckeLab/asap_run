"""
Out-of-core Welch t_test_approx for de_approx.v8.py.

Fast path: sidecar loom next to the input loom
  ``foo.loom`` -> ``foo.chunked_by_gene.loom``
with a compressed, gene-oriented copy of the expression matrix under
  ``/layers/matrix_chunked_by_gene``           (from ``/matrix``)
  ``/layers/<layer>_chunked_by_gene``          (from ``/layers/<layer>``)

No Annot / output.json registration — cache file only. Safe to delete before archive.

Concurrent builds of the same sidecar are serialized with an exclusive flock on
``*.chunked_by_gene.loom.lock``; waiters re-check and reuse the finished cache.

Gene-block reads + BLAS GEMM across groups. Count tables: library sizes from
/col_attrs/_Depth when aligned; else a matrix pass. Working expression =
normalize_total(1e4) + log1p; Avg. Exp. uses raw.
"""
from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import sys
import threading
import time
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

import h5py
import numpy as np

# Target bytes for one float32 (gene_block x n_cells) slab during accumulate.
_GENE_BLOCK_TARGET_BYTES = 512 * 1024 * 1024
_STREAM_IF_DENSE_BYTES = 2 * 1024 ** 3
_CHUNKED_BY_GENE_SUFFIX = ".chunked_by_gene.loom"
_ASAP_CACHE_ATTR = "asap_cache"
_ASAP_CACHE_SOURCE_ATTR = "asap_cache_source_dataset"
_ASAP_CACHE_FINGERPRINT_ATTR = "asap_cache_source_fingerprint"
# HDF5 chunk target (~64 MiB uncompressed float32) for gene-friendly layout.
_HDF5_CHUNK_TARGET_BYTES = 64 * 1024 * 1024
# Largest float32 band (genes x all cells) read from the source loom per step of the sidecar build.
_BUILD_BAND_MAX_BYTES = 8 * 1024 ** 3

# Threads that inflate / deflate HDF5 chunks (zlib releases the GIL; h5py's own filter pipeline runs one chunk at a
# time). Capped by OMP_NUM_THREADS and the CPUs this process may use.
_IO_THREADS_MAX = 16
# HDF5 calls from worker threads, one at a time: h5py's own global lock (phil), which every h5py call takes. With a
# separate lock, read_direct_chunk could run during another thread's h5py call and fail now and then ("Can't read
# unprocessed chunk data"; agent A, FINDINGS.md 11:36). Worker threads call nothing else from h5py: the geometry is
# read beforehand in the calling thread.
try:
    from h5py._objects import phil as _H5_LOCK
except ImportError:  # pragma: no cover
    _H5_LOCK = threading.RLock()


def _io_threads() -> int:
    n = os.environ.get("OMP_NUM_THREADS", "").strip()
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(cpus, int(n) if n.isdigit() else cpus, _IO_THREADS_MAX))


def _chunk_decoder(ds: h5py.Dataset):
    """Read one stored chunk and inflate it outside the HDF5 filter pipeline: zlib releases the GIL, so threads
    decompress in parallel. None when the dataset uses other filters (blocks are then read with h5py slicing).
    Same as hvg.v8.py's _chunk_decoder (with agent A's locking fix), plus the shuffle filter used by the sidecar.
    The geometry is attached to the function (ds_shape, chunks, dtype) so that threads need no h5py call."""
    with _H5_LOCK:
        if ds.chunks is None or ds.dtype.kind not in "fiu" or ds.dtype.byteorder == ">":
            return None
        dcpl = ds.id.get_create_plist()
        filters = [dcpl.get_filter(i)[0] for i in range(dcpl.get_nfilters())]
        if filters not in ([], [h5py.h5z.FILTER_DEFLATE], [h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE]):
            return None
        dsid, ds_shape, shape, dtype, fill = ds.id, tuple(ds.shape), tuple(ds.chunks), ds.dtype, ds.fillvalue
    nbytes = int(np.prod(shape)) * dtype.itemsize

    def decode(offset):
        with _H5_LOCK:
            try:
                mask, raw = dsid.read_direct_chunk(offset)
            except Exception:
                if dsid.get_chunk_info_by_coord(offset).byte_offset is not None:
                    raise  # a stored chunk that could not be read: never replace it by the fill value
                raw = None  # chunk never written: fill value
        if raw is None:
            return np.full(shape, fill, dtype=dtype)
        for i in reversed(range(len(filters))):  # undo the pipeline in reverse; bit i of mask = filter i skipped
            if mask & (1 << i):
                continue
            if filters[i] == h5py.h5z.FILTER_DEFLATE:
                raw = zlib.decompress(raw, bufsize=nbytes)  # one output buffer: the GIL is released once
            else:  # shuffle: byte j of every element stored together; np.copyto releases the GIL, tobytes() does not
                b = np.frombuffer(raw, dtype=np.uint8)
                u = np.empty((b.size // dtype.itemsize, dtype.itemsize), dtype=np.uint8)
                np.copyto(u, b.reshape(dtype.itemsize, -1).T)
                raw = u
        return np.frombuffer(raw, dtype=dtype).reshape(shape)

    decode.ds_shape, decode.chunks, decode.dtype = ds_shape, shape, dtype
    return decode


def _read_rows(decode, g0: int, g1: int, pool: ThreadPoolExecutor) -> np.ndarray:
    """Rows g0:g1 of decode's dataset as float32 (g0 on a chunk-row boundary), its chunks inflated in parallel."""
    cr, cc = int(decode.chunks[0]), int(decode.chunks[1])
    n_cols = int(decode.ds_shape[1])
    out = np.empty((g1 - g0, n_cols), dtype=np.float32)

    def task(off):
        r0, k0 = off
        r1, k1 = min(r0 + cr, g1), min(k0 + cc, n_cols)
        out[r0 - g0:r1 - g0, k0:k1] = decode(off)[:r1 - r0, :k1 - k0]

    for _ in pool.map(task, [(r0, k0) for r0 in range(g0, g1, cr) for k0 in range(0, n_cols, cc)]):
        pass
    return out


def _write_rows_direct(ds: h5py.Dataset, block: np.ndarray, g0: int, pool: ThreadPoolExecutor, level: int) -> None:
    """ds[g0:g0 + len(block), :] = block for a shuffle + deflate dataset, g0 on a chunk-row boundary and the block
    ending on one (or at the last row): chunks are shuffled and deflated in parallel by pool (no h5py call in the
    threads), then stored with write_direct_chunk by the calling thread. Edge chunks are zero-padded to the full
    chunk shape, as HDF5 stores them."""
    with _H5_LOCK:
        dsid, (cr, cc), dtype = ds.id, (int(ds.chunks[0]), int(ds.chunks[1])), ds.dtype
    n_rows, n_cols = block.shape
    size = dtype.itemsize

    def compress(off):
        r0, k0 = off
        r1, k1 = min(r0 + cr, n_rows), min(k0 + cc, n_cols)
        buf = np.zeros((cr, cc), dtype=dtype)
        buf[:r1 - r0, :k1 - k0] = block[r0:r1, k0:k1]
        shuffled = np.empty((size, cr * cc), dtype=np.uint8)
        np.copyto(shuffled, buf.view(np.uint8).reshape(-1, size).T)  # releases the GIL, unlike tobytes()
        return (g0 + r0, k0), zlib.compress(shuffled, level)

    for off, data in pool.map(compress, [(r0, k0) for r0 in range(0, n_rows, cr) for k0 in range(0, n_cols, cc)]):
        with _H5_LOCK:
            dsid.write_direct_chunk(off, data)


def gene_block_size(n_cells: int, target_bytes: int = _GENE_BLOCK_TARGET_BYTES) -> int:
    per_gene = max(int(n_cells), 1) * 4
    return int(max(32, min(2048, target_bytes // per_gene)))


def dense_matrix_nbytes(n_genes: int, n_cells: int, itemsize: int = 4) -> int:
    return int(n_genes) * int(n_cells) * int(itemsize)


def should_stream_dense(n_genes: int, n_cells: int, itemsize: int = 4) -> bool:
    if os.environ.get("ASAP_DE_FORCE_STREAM", "").strip().lower() in ("1", "true", "yes"):
        return True
    return dense_matrix_nbytes(n_genes, n_cells, itemsize) >= _STREAM_IF_DENSE_BYTES


def loom_path_is_dense_dataset(loom_file: h5py.File, dataset_path: str) -> bool:
    if dataset_path not in loom_file:
        return False
    return isinstance(loom_file[dataset_path], h5py.Dataset)


def source_dataset_fingerprint(loom_file: h5py.File, dataset_path: str) -> str:
    """
    Identity of the source matrix, used to validate expression caches.

    Unlike the loom mtime, it does not change when other datasets or attrs of the loom are written,
    but it does change when this matrix is rewritten: HDF5 object address, on-disk size, shape and
    dtype of the dataset(s), plus a hash of a few small, cheap-to-read pieces of the values.
    """
    node = loom_file[dataset_path]
    h = hashlib.sha1()

    def _add(ds: h5py.Dataset) -> None:
        h.update(repr((ds.name, tuple(ds.shape), str(ds.dtype),
                       int(h5py.h5o.get_info(ds.id).addr), int(ds.id.get_storage_size()))).encode())

    if isinstance(node, h5py.Dataset):
        _add(node)
        if node.ndim == 2 and node.shape[0] > 0 and node.shape[1] > 0:
            r, c = min(64, int(node.shape[0])), min(64, int(node.shape[1]))
            h.update(np.ascontiguousarray(node[:r, :c]).tobytes())
            h.update(np.ascontiguousarray(node[-r:, -c:]).tobytes())
    else:  # sparse group (data / indices / indptr)
        for key in ("data", "indices", "indptr"):
            if key in node:
                ds = node[key]
                _add(ds)
                n = int(ds.shape[0]) if ds.ndim else 0
                if n > 0:
                    h.update(np.ascontiguousarray(ds[: min(n, 4096)]).tobytes())
                    h.update(np.ascontiguousarray(ds[max(0, n - 4096):]).tobytes())
        h.update(repr(sorted((str(k), str(v)) for k, v in node.attrs.items())).encode())
    return h.hexdigest()


def chunked_by_gene_loom_path(loom_path: str) -> Path:
    """``dir/foo.loom`` -> ``dir/foo.chunked_by_gene.loom`` (sibling cache file)."""
    p = Path(loom_path).resolve()
    if p.suffix == ".loom":
        return p.with_name(f"{p.stem}{_CHUNKED_BY_GENE_SUFFIX}")
    return p.with_name(f"{p.name}{_CHUNKED_BY_GENE_SUFFIX}")


def chunked_by_gene_dataset_path(input_dataset: str) -> str:
    """
    Path inside the sidecar loom for the gene-chunked copy.

    /matrix              -> /layers/matrix_chunked_by_gene
    /layers/normalized   -> /layers/normalized_chunked_by_gene
    """
    ds = (input_dataset or "").strip()
    if ds in ("/matrix", "matrix"):
        return "/layers/matrix_chunked_by_gene"
    if ds.startswith("/layers/"):
        name = ds[len("/layers/") :].strip("/")
        if not name:
            raise ValueError(f"invalid input_dataset {input_dataset!r}")
        return f"/layers/{name}_chunked_by_gene"
    name = ds.strip("/").replace("/", "_")
    if not name:
        raise ValueError(f"invalid input_dataset {input_dataset!r}")
    return f"/layers/{name}_chunked_by_gene"


def _hdf5_gene_chunks(n_genes: int, n_cells: int) -> tuple[int, int]:
    """Gene-oriented chunks: prefer many cells per chunk so gene-block reads stay efficient."""
    g = int(min(64, max(1, n_genes)))
    c = int(max(1, n_cells))
    max_bytes = _HDF5_CHUNK_TARGET_BYTES
    while g * c * 4 > max_bytes and c > 4096:
        c = max(4096, c // 2)
    while g * c * 4 > max_bytes and g > 1:
        g = max(1, g // 2)
    return (g, min(c, n_cells))


def _perf_enabled() -> bool:
    return os.environ.get("ASAP_DE_PERF_LOG", "").strip().lower() in ("1", "true", "yes")


def _perf_log(msg: str) -> None:
    if _perf_enabled():
        print(msg, file=sys.stderr, flush=True)  # stdout carries the output JSON when -o is not set


def open_h5_with_retry(path, mode: str = "r", max_wait: int = 600) -> h5py.File:
    """Open an HDF5 file, retrying every second while it is locked by another job (same 600 s limit as the other v8 scripts)."""
    elapsed = 0
    while True:
        try:
            return h5py.File(path, mode)
        except BlockingIOError:  # HDF5 file lock held by another process; other errors fail immediately
            if elapsed >= max_wait:
                raise
            time.sleep(1)
            elapsed += 1


def _cache_dataset_valid(dset: h5py.Dataset, shape: tuple[int, int], source_dataset: str, fingerprint: str) -> bool:
    if tuple(dset.shape) != shape:
        return False
    if dset.dtype != np.float32:
        return False
    if dset.attrs.get(_ASAP_CACHE_ATTR) not in (1, True, b"1", "1"):
        return False
    src = dset.attrs.get(_ASAP_CACHE_SOURCE_ATTR)
    if src is None:
        return False
    if isinstance(src, bytes):
        src = src.decode("utf-8", errors="replace")
    if str(src) != str(source_dataset):
        return False
    fp = dset.attrs.get(_ASAP_CACHE_FINGERPRINT_ATTR)  # absent on caches built before fingerprints: rebuild
    if isinstance(fp, bytes):
        fp = fp.decode("utf-8", errors="replace")
    return fp is not None and str(fp) == str(fingerprint)


def _try_chunked_by_gene_cache_hit(
    cache_loom: Path,
    dest_ds_path: str,
    shape: tuple[int, int],
    input_dataset: str,
    fingerprint: str,
) -> bool:
    if not cache_loom.is_file():
        return False
    try:
        with h5py.File(cache_loom, "r") as cached:
            if dest_ds_path not in cached:
                return False
            if not _cache_dataset_valid(cached[dest_ds_path], shape, input_dataset, fingerprint):
                warnings.warn(
                    f"Expression chunked_by_gene cache {str(cache_loom)!r}::{dest_ds_path} "
                    f"shape/dtype/attrs/source fingerprint do not match source; rebuilding that dataset."
                )
                return False
            _perf_log(
                f"[de_perf] chunked_by_gene cache hit {cache_loom}::{dest_ds_path} shape={shape}"
            )
            return True
    except Exception as exc:
        warnings.warn(
            f"Could not open chunked_by_gene cache {str(cache_loom)!r}: {exc}; rebuilding."
        )
        return False


@contextmanager
def _exclusive_file_lock(lock_path: Path) -> Iterator[None]:
    """
    Cross-process exclusive lock for sidecar builds.
    Waiters block in fcntl.flock until the holder finishes (lock released on close/crash).
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = open(lock_path, "a+", encoding="utf-8")
    t0 = time.perf_counter()
    _perf_log(f"[de_perf] waiting for chunked_by_gene lock {lock_path}")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        waited = time.perf_counter() - t0
        _perf_log(f"[de_perf] acquired chunked_by_gene lock {lock_path} (waited {waited:.1f}s)")
        yield
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()


def _build_read_rows(src_dataset: h5py.Dataset, n_cells: int, dest_rows: int, default_rows: int) -> int:
    """
    Gene rows read from the source per step of the sidecar build. A loom /matrix is chunked 1024 x 1024 (genes x
    cells), so a band thinner than one chunk row inflates every compressed chunk once per band it overlaps (about 8
    times with 124-gene bands at 1M cells). Read whole source chunk rows when such a band fits in
    _BUILD_BAND_MAX_BYTES, rounded to whole sidecar chunk rows so no sidecar chunk is written twice.
    """
    dest_rows = max(1, int(dest_rows))
    default_rows = max(dest_rows, (int(default_rows) // dest_rows) * dest_rows)
    src_chunks = src_dataset.chunks
    if not src_chunks:
        return default_rows
    rows = int(src_chunks[0])
    rows = ((rows + dest_rows - 1) // dest_rows) * dest_rows
    if rows * max(int(n_cells), 1) * 4 > _BUILD_BAND_MAX_BYTES:
        return default_rows
    return rows


def _build_chunked_by_gene_dataset(
    loom_path: str,
    input_dataset: str,
    cache_loom: Path,
    dest_ds_path: str,
    shape: tuple[int, int],
    fingerprint: str,
) -> None:
    n_genes, n_cells = shape
    tmp_path = cache_loom.parent / f"{cache_loom.name}._tmp_.{os.getpid()}"
    if tmp_path.exists():
        if tmp_path.is_file():
            tmp_path.unlink()
        else:
            shutil.rmtree(tmp_path)

    if cache_loom.is_file():
        shutil.copy2(cache_loom, tmp_path)
        mode = "a"
    else:
        mode = "w"

    chunks = _hdf5_gene_chunks(n_genes, n_cells)
    t0 = time.perf_counter()
    try:
        with open_h5_with_retry(loom_path, "r") as src:
            if not loom_path_is_dense_dataset(src, input_dataset):
                raise ValueError(f"chunked_by_gene cache requires a dense dataset at {input_dataset!r}")
            if source_dataset_fingerprint(src, input_dataset) != fingerprint:
                raise ValueError(f"{input_dataset!r} was rewritten while building its chunked_by_gene cache; please retry.")
            dataset = src[input_dataset]
            gblock = _build_read_rows(dataset, n_cells, chunks[0], gene_block_size(n_cells))
            _perf_log(
                f"[de_perf] building chunked_by_gene {tmp_path}::{dest_ds_path} "
                f"shape={shape} chunks={chunks} gene_block={gblock}"
            )
            with h5py.File(tmp_path, mode) as dst:
                if "layers" not in dst:
                    dst.create_group("layers")
                if dest_ds_path in dst:
                    del dst[dest_ds_path]
                out = dst.create_dataset(
                    dest_ds_path,
                    shape=shape,
                    dtype=np.float32,
                    chunks=chunks,
                    compression="gzip",
                    compression_opts=4,
                    shuffle=True,
                )
                out.attrs[_ASAP_CACHE_ATTR] = 1
                out.attrs[_ASAP_CACHE_SOURCE_ATTR] = str(input_dataset)
                out.attrs[_ASAP_CACHE_FINGERPRINT_ATTR] = str(fingerprint)
                # Source chunks are inflated and sidecar chunks deflated in parallel threads; the stored values are
                # the same as with out[g0:g1, :] = dataset[g0:g1, :].
                decode = _chunk_decoder(dataset)
                src_rows = int(dataset.chunks[0]) if dataset.chunks else 0
                with ThreadPoolExecutor(_io_threads()) as pool:
                    for g0 in range(0, n_genes, gblock):
                        g1 = min(n_genes, g0 + gblock)
                        if decode is not None and g0 % src_rows == 0:
                            block = _read_rows(decode, g0, g1, pool)
                        else:
                            with _H5_LOCK:
                                block = np.asarray(dataset[g0:g1, :], dtype=np.float32)
                        if g0 % chunks[0] == 0 and (g1 % chunks[0] == 0 or g1 == n_genes):
                            _write_rows_direct(out, block, g0, pool, 4)
                        else:
                            with _H5_LOCK:
                                out[g0:g1, :] = block
                        if _perf_enabled() and (g0 // gblock) % 20 == 0:
                            _perf_log(f"[de_perf] chunked_by_gene write genes {g0}:{g1}/{n_genes}")
        os.replace(str(tmp_path), str(cache_loom))
    except Exception:
        if tmp_path.exists():
            try:
                if tmp_path.is_file():
                    tmp_path.unlink()
                else:
                    shutil.rmtree(tmp_path)
            except OSError:
                pass
        raise

    size_gib = cache_loom.stat().st_size / (1024 ** 3)
    _perf_log(
        f"[de_perf] chunked_by_gene ready {cache_loom}::{dest_ds_path} "
        f"in {time.perf_counter() - t0:.1f}s (file {size_gib:.2f} GiB on disk; "
        f"dense float32 would be {dense_matrix_nbytes(*shape) / (1024**3):.1f} GiB)"
    )


def ensure_expression_chunked_by_gene_cache(
    loom_path: str,
    input_dataset: str,
    *,
    cache_loom_path: Path | None = None,
) -> tuple[Path, str]:
    """
    Ensure a compressed gene-chunked float32 copy exists in the sidecar loom.
    Builds by streaming gene blocks from the source loom (no full densify in RAM).
    Concurrent callers share one build via an exclusive flock; waiters reuse the result.
    Returns (sidecar_loom_path, dataset_path_inside_sidecar).
    """
    cache_loom = Path(cache_loom_path) if cache_loom_path is not None else chunked_by_gene_loom_path(loom_path)
    dest_ds_path = chunked_by_gene_dataset_path(input_dataset)

    with open_h5_with_retry(loom_path, "r") as src:
        if not loom_path_is_dense_dataset(src, input_dataset):
            raise ValueError(f"chunked_by_gene cache requires a dense dataset at {input_dataset!r}")
        shape = (int(src[input_dataset].shape[0]), int(src[input_dataset].shape[1]))
        fingerprint = source_dataset_fingerprint(src, input_dataset)

    if _try_chunked_by_gene_cache_hit(cache_loom, dest_ds_path, shape, input_dataset, fingerprint):
        return cache_loom, dest_ds_path

    lock_path = cache_loom.with_name(f"{cache_loom.name}.lock")
    with _exclusive_file_lock(lock_path):
        # Another process may have finished while we waited.
        if _try_chunked_by_gene_cache_hit(cache_loom, dest_ds_path, shape, input_dataset, fingerprint):
            return cache_loom, dest_ds_path
        _build_chunked_by_gene_dataset(loom_path, input_dataset, cache_loom, dest_ds_path, shape, fingerprint)

    if not _try_chunked_by_gene_cache_hit(cache_loom, dest_ds_path, shape, input_dataset, fingerprint):
        raise RuntimeError(
            f"chunked_by_gene cache {str(cache_loom)!r}::{dest_ds_path} missing after build"
        )
    return cache_loom, dest_ds_path


# Backward-compatible aliases (old .npy API names used by callers/tests).
def expression_npy_cache_path(loom_path: str, input_dataset: str) -> Path:
    """Deprecated alias: returns the chunked_by_gene sidecar loom path."""
    return chunked_by_gene_loom_path(loom_path)


def ensure_expression_npy_cache(
    loom_path: str,
    input_dataset: str,
    *,
    cache_path: Path | None = None,
) -> Path:
    """Deprecated alias: builds chunked_by_gene sidecar; returns its path."""
    cache_loom, _ = ensure_expression_chunked_by_gene_cache(
        loom_path, input_dataset, cache_loom_path=cache_path
    )
    return cache_loom


@contextmanager
def open_chunked_by_gene_matrix(
    loom_path: str,
    input_dataset: str,
) -> Iterator[h5py.Dataset]:
    """Build/reuse sidecar and yield the float32 gene-chunked dataset (file stays open)."""
    cache_loom, dest_ds = ensure_expression_chunked_by_gene_cache(loom_path, input_dataset)
    f = open_h5_with_retry(cache_loom, "r")
    try:
        yield f[dest_ds]
    finally:
        f.close()


def depth_describes_dataset(input_dataset: str) -> bool:
    """/col_attrs/_Depth holds the library sizes of /matrix only; other count layers use their own column sums."""
    return (input_dataset or "").strip().strip("/") == "matrix"


def _library_sizes_from_loom(loom_file: h5py.File, n_cells: int) -> np.ndarray | None:
    if "/col_attrs/_Depth" not in loom_file:
        return None
    depth = loom_file["/col_attrs/_Depth"][:]
    if int(depth.shape[0]) != n_cells:
        warnings.warn(
            f"/col_attrs/_Depth length {depth.shape[0]} != n_cells {n_cells}; "
            "will derive library sizes from the matrix."
        )
        return None
    return np.asarray(depth, dtype=np.float64).ravel()


def _library_sizes_from_matrix(matrix, gblock: int) -> np.ndarray:
    n_genes, n_cells = int(matrix.shape[0]), int(matrix.shape[1])
    lib = np.zeros(n_cells, dtype=np.float64)
    t0 = time.perf_counter() if _perf_enabled() else 0.0
    for g0 in range(0, n_genes, gblock):
        g1 = min(n_genes, g0 + gblock)
        lib += np.asarray(matrix[g0:g1, :], dtype=np.float64).sum(axis=0)
    _perf_log(f"[de_perf] library_sizes from matrix: {time.perf_counter() - t0:.3f}s")
    return lib


def _count_scale(lib_sizes: np.ndarray) -> np.ndarray:
    scale = np.empty(lib_sizes.shape[0], dtype=np.float32)
    np.divide(1e4, lib_sizes, out=scale, where=lib_sizes > 0)
    scale[lib_sizes <= 0] = 0.0
    return scale


def _one_hot_weights(inv: np.ndarray, n_groups: int, dtype=np.float32) -> np.ndarray:
    n_cells = int(inv.shape[0])
    W = np.zeros((n_cells, n_groups), dtype=dtype)
    for gi in range(n_groups):
        W[inv == gi, gi] = 1
    return W


def _accumulate_gene_blocks(
    matrix,
    *,
    W: np.ndarray,
    is_count: bool,
    scale: np.ndarray | None,
    gblock: int,
):
    n_genes, n_cells = (int(matrix.shape[0]), int(matrix.shape[1]))
    n_groups = int(W.shape[1])
    if W.shape[0] != n_cells:
        raise ValueError("W rows must equal n_cells")

    sum_g = np.zeros((n_groups, n_genes), dtype=np.float64)
    sumsq_g = np.zeros((n_groups, n_genes), dtype=np.float64)
    sum_all = np.zeros(n_genes, dtype=np.float64)
    sumsq_all = np.zeros(n_genes, dtype=np.float64)
    if is_count:
        raw_sum_g = np.zeros((n_groups, n_genes), dtype=np.float64)
        raw_sum_all = np.zeros(n_genes, dtype=np.float64)
        if scale is None or scale.shape[0] != n_cells:
            raise ValueError("count path requires per-cell scale")
    else:
        raw_sum_g = None
        raw_sum_all = None

    kept = (W.sum(axis=1) > 0).astype(np.float32, copy=False)
    W64 = W.astype(np.float64, copy=False)
    kept64 = kept.astype(np.float64, copy=False)
    scale64 = scale.astype(np.float64, copy=False) if scale is not None else None

    t0 = time.perf_counter() if _perf_enabled() else 0.0
    n_blocks = 0
    for g0, g1, raw32 in iter_gene_blocks(matrix, gblock):
        if is_count:
            raw_sum_all[g0:g1] = raw32.astype(np.float64, copy=False) @ kept64  # kept cells only, like sum_all
            raw_sum_g[:, g0:g1] = (raw32.astype(np.float64, copy=False) @ W64).T
            work = raw32.astype(np.float64, copy=False)
            work *= scale64
            np.log1p(work, out=work)
            sum_all[g0:g1] = work @ kept64
            work_sq = np.multiply(work, work)
            sumsq_all[g0:g1] = work_sq @ kept64
            sum_g[:, g0:g1] = (work @ W64).T
            sumsq_g[:, g0:g1] = (work_sq @ W64).T
        else:
            work = raw32
            sum_all[g0:g1] = work @ kept
            work_sq = np.multiply(work, work)
            sumsq_all[g0:g1] = work_sq @ kept
            sum_g[:, g0:g1] = (work @ W).T
            sumsq_g[:, g0:g1] = (work_sq @ W).T
        n_blocks += 1

    _perf_log(
        f"[de_perf] gene_block accumulate: {time.perf_counter() - t0:.3f}s "
        f"blocks={n_blocks} genes={n_genes} cells={n_cells} groups={n_groups} gene_block={gblock}"
    )
    return sum_g, sumsq_g, sum_all, sumsq_all, raw_sum_g, raw_sum_all


def _finalize_all_markers(
    unique_groups: np.ndarray,
    n_g: np.ndarray,
    sum_g: np.ndarray,
    sumsq_g: np.ndarray,
    sum_all: np.ndarray,
    sumsq_all: np.ndarray,
    raw_sum_g: np.ndarray | None,
    raw_sum_all: np.ndarray | None,
    is_count: bool,
    mean_var_from_sums: Callable,
    welch_ttest_from_mean_var: Callable,
    bh_fdr: Callable,
):
    n_tot = float(n_g.sum())
    results = {}
    for gi in range(int(unique_groups.size)):
        n_gi = float(n_g[gi])
        n_r = n_tot - n_gi
        sum_r = sum_all - sum_g[gi]
        sumsq_r = sumsq_all - sumsq_g[gi]
        mean_g, var_g = mean_var_from_sums(sum_g[gi], sumsq_g[gi], n_gi)
        mean_r, var_r = mean_var_from_sums(sum_r, sumsq_r, n_r)
        pvals, lfc = welch_ttest_from_mean_var(mean_g, var_g, n_gi, mean_r, var_r, n_r)
        padj = bh_fdr(pvals)
        if is_count:
            ave_g1 = raw_sum_g[gi] / n_gi
            ave_g2 = (raw_sum_all - raw_sum_g[gi]) / n_r
        else:
            ave_g1 = sum_g[gi] / n_gi
            ave_g2 = sum_r / n_r
        results[str(unique_groups[gi])] = (pvals, padj, lfc, ave_g1, ave_g2)
    return results


def run_t_test_approx_all_markers_stream(
    loom_path: str,
    input_dataset: str,
    group_labels: np.ndarray,
    is_count: bool,
    *,
    cell_keep: np.ndarray | None = None,
    mean_var_from_sums: Callable,
    welch_ttest_from_mean_var: Callable,
    bh_fdr: Callable,
):
    gl = np.asarray(group_labels).ravel()
    with open_chunked_by_gene_matrix(loom_path, input_dataset) as matrix:
        n_genes, n_cells = (int(matrix.shape[0]), int(matrix.shape[1]))
        if gl.shape[0] != n_cells:
            raise ValueError(f"group_labels length {gl.shape[0]} does not match n_cells {n_cells}")

        if cell_keep is not None:
            present_mask = np.asarray(cell_keep, dtype=bool).ravel()
            if present_mask.shape[0] != n_cells:
                raise ValueError("cell_keep length must match n_cells")
        else:
            present_mask = np.ones(n_cells, dtype=bool)

        gl_str = gl.astype(str) if gl.dtype.kind in ("U", "S", "O") else np.array([str(x) for x in gl], dtype=object)
        present_labels = gl_str[present_mask]
        unique_groups = np.array(sorted(set(present_labels.tolist())), dtype=object)
        n_groups = int(unique_groups.size)
        if n_groups < 2:
            raise ValueError("FindAllMarkers streaming requires at least 2 groups among kept cells")

        inv = np.full(n_cells, -1, dtype=np.int32)
        for gi, g in enumerate(unique_groups):
            inv[(gl_str == str(g)) & present_mask] = gi

        n_g = np.array([(inv == gi).sum() for gi in range(n_groups)], dtype=np.float64)
        W = _one_hot_weights(inv, n_groups, dtype=np.float32)
        gblock = gene_block_size(n_cells)

        scale = None
        if is_count:
            lib = None
            if depth_describes_dataset(input_dataset):
                with open_h5_with_retry(loom_path, "r") as f:
                    lib = _library_sizes_from_loom(f, n_cells)
            if lib is None:
                lib = _library_sizes_from_matrix(matrix, gblock)
            scale = _count_scale(lib)

        sum_g, sumsq_g, sum_all, sumsq_all, raw_sum_g, raw_sum_all = _accumulate_gene_blocks(
            matrix, W=W, is_count=is_count, scale=scale, gblock=gblock
        )
        return _finalize_all_markers(
            unique_groups, n_g, sum_g, sumsq_g, sum_all, sumsq_all,
            raw_sum_g, raw_sum_all, is_count,
            mean_var_from_sums, welch_ttest_from_mean_var, bh_fdr,
        )


def run_t_test_approx_pairwise_stream(
    loom_path: str,
    input_dataset: str,
    mask1: np.ndarray,
    mask2: np.ndarray,
    is_count: bool,
    *,
    mean_var_from_sums: Callable,
    welch_ttest_from_mean_var: Callable,
    bh_fdr: Callable,
):
    m1 = np.asarray(mask1, dtype=bool).ravel()
    m2 = np.asarray(mask2, dtype=bool).ravel()
    with open_chunked_by_gene_matrix(loom_path, input_dataset) as matrix:
        n_genes, n_cells = (int(matrix.shape[0]), int(matrix.shape[1]))
        if m1.shape[0] != n_cells or m2.shape[0] != n_cells:
            raise ValueError("mask length must match n_cells")

        W = np.column_stack([m1.astype(np.float32), m2.astype(np.float32)])
        n1 = float(m1.sum())
        n2 = float(m2.sum())
        gblock = gene_block_size(n_cells)

        scale = None
        if is_count:
            lib = None
            if depth_describes_dataset(input_dataset):
                with open_h5_with_retry(loom_path, "r") as f:
                    lib = _library_sizes_from_loom(f, n_cells)
            if lib is None:
                lib = _library_sizes_from_matrix(matrix, gblock)
            scale = _count_scale(lib)

        sum_g, sumsq_g, sum_all, sumsq_all, raw_sum_g, raw_sum_all = _accumulate_gene_blocks(
            matrix, W=W, is_count=is_count, scale=scale, gblock=gblock
        )
        sum1, sum2 = sum_g[0], sum_g[1]
        sumsq1, sumsq2 = sumsq_g[0], sumsq_g[1]
        mean1, var1 = mean_var_from_sums(sum1, sumsq1, n1)
        mean2, var2 = mean_var_from_sums(sum2, sumsq2, n2)
        pvals, lfc = welch_ttest_from_mean_var(mean1, var1, n1, mean2, var2, n2)
        padj = bh_fdr(pvals)
        if is_count:
            ave_g1 = raw_sum_g[0] / n1
            ave_g2 = raw_sum_g[1] / n2
        else:
            ave_g1 = sum1 / n1
            ave_g2 = sum2 / n2
        return pvals, padj, lfc, ave_g1, ave_g2


# ---------------------------------------------------------------------------------------------------------------------
# Per-gene group statistics for de.v8.py (wilcoxon, t_test, t_test_overestim_var) in one pass over the sidecar.
#
# For each gene and each cell group k (cells coded 0..K-1, -1 = not tested): rank sum of the group's cells among all
# coded cells (average ranks for ties), sum of (t^3 - t) over tie blocks, sum and sum of float32 squares of the tested
# values, sum of the input values, number of cells with input > 0; and per tau category the sum of the tau values.
# Zeros, about 95% of a single-cell matrix, form one tie block whose rank is known without sorting, so only non-zero
# values are sorted (the presto approach: Korsunsky et al., bioRxiv 2019, doi:10.1101/653253).
# ---------------------------------------------------------------------------------------------------------------------

_GROUP_STATS_KERNEL = None


def _group_stats_kernel():
    """Compile the numba kernel once (numba is imported only when this path runs)."""
    global _GROUP_STATS_KERNEL
    if _GROUP_STATS_KERNEL is not None:
        return _GROUP_STATS_KERNEL
    import numba

    @numba.njit(parallel=True, nogil=True, cache=False)
    def kernel(raw, work, tauv, code, n_k, tcode, do_ranks,
               out_rank, out_tie, out_s1, out_s2, out_raw, out_det, out_tau):
        nb = raw.shape[0]
        n_cells = raw.shape[1]
        n_codes = n_k.shape[0]
        n_coded = 0
        for k in range(n_codes):
            n_coded += n_k[k]
        n_buf = n_coded if do_ranks else 0
        for j in numba.prange(nb):
            vals = np.empty(n_buf, dtype=np.float32)
            grp = np.empty(n_buf, dtype=np.int32)
            nz_k = np.zeros(n_codes, dtype=np.int64)
            nnz = 0
            n_neg = 0
            for c in range(n_cells):
                v = raw[j, c]
                if v == 0:  # adds nothing to any sum: its tested and tau values are 0 too; ranks count zeros below
                    continue
                k = code[c]
                if k >= 0:
                    w = work[j, c]
                    out_s1[k, j] += w
                    out_s2[k, j] += w * w  # float32 square, as scanpy's mean_var (power(x, 2) on float32)
                    out_raw[k, j] += v
                    if v > 0:
                        out_det[k, j] += 1.0
                    if do_ranks and w != 0:
                        vals[nnz] = w
                        grp[nnz] = k
                        nnz += 1
                        nz_k[k] += 1
                        if w < 0:
                            n_neg += 1
                t = tcode[c]
                if t >= 0:
                    out_tau[t, j] += tauv[j, c]
            if not do_ranks:
                continue
            n0 = n_coded - nnz  # zeros: one tie block, ranked after the negative values
            order = np.argsort(vals[:nnz])
            tie = 0.0
            i = 0
            while i < nnz:
                vi = vals[order[i]]
                e = i + 1
                while e < nnz and vals[order[e]] == vi:
                    e += 1
                first = i + 1 if vi < 0 else i + 1 + n0
                avg = 0.5 * (first + (first + (e - i) - 1))
                t_len = float(e - i)
                tie += t_len * t_len * t_len - t_len
                for q in range(i, e):
                    out_rank[grp[order[q]], j] += avg
                i = e
            if n0 > 0:
                avg0 = n_neg + 0.5 * (n0 + 1)
                z = float(n0)
                tie += z * z * z - z
                for k in range(n_codes):
                    out_rank[k, j] += (n_k[k] - nz_k[k]) * avg0
            out_tie[j] = tie

    _GROUP_STATS_KERNEL = kernel
    return kernel


def _set_numba_threads() -> None:
    """As many numba threads as OMP_NUM_THREADS (capped at 64 by the scripts' preamble) and the CPUs this process may
    use (Slurm/taskset affinity). Each gene is computed by one thread, so results do not depend on this number."""
    import numba
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    n = os.environ.get("OMP_NUM_THREADS", "").strip()
    n = int(n) if n.isdigit() else cpus
    numba.set_num_threads(max(1, min(n, cpus, numba.config.NUMBA_NUM_THREADS)))


def read_block_rows(matrix, n_cells: int, min_chunk_reads: int = 0) -> int:
    """Gene rows per read: whole HDF5 chunk rows of the sidecar (a chunk read in two blocks is inflated twice), and
    enough of them that a block holds at least min_chunk_reads chunks (so that every reader thread has one)."""
    rows = gene_block_size(n_cells)
    chunks = getattr(matrix, "chunks", None)
    if chunks:
        c = int(chunks[0])
        rows = max(1, rows // c) * c
        if min_chunk_reads > 0:
            per_row = -(-int(matrix.shape[1]) // int(chunks[1]))  # chunks along the cell axis
            rows = max(rows, -(-int(min_chunk_reads) // per_row) * c)
    return rows


def iter_gene_blocks(matrix, rows: int, min_chunk_reads: int = 0):
    """Yield (g0, g1, float32 block) for consecutive blocks of `rows` genes (the last one may be shorter).
    Reads go by whole chunk rows (a chunk read in two blocks would be inflated twice), at least min_chunk_reads chunks
    per read, and the next read runs in a background thread while the caller computes; the chunks of a deflate
    (+ shuffle) dataset are inflated in parallel. Block boundaries depend only on `rows`, so per-block float32
    products (de_approx) give the same results as reading matrix[g0:g1, :] block by block."""
    with _H5_LOCK:
        n_genes, n_cols = int(matrix.shape[0]), int(matrix.shape[1])
        chunks = getattr(matrix, "chunks", None) if isinstance(matrix, h5py.Dataset) else None
    if n_genes == 0:
        return
    decode = _chunk_decoder(matrix) if chunks else None
    n_threads = _io_threads()
    unit = int(rows)
    if chunks:
        cr = int(chunks[0])
        unit = -(-unit // cr) * cr
        if min_chunk_reads > 0:
            unit = max(unit, -(-int(min_chunk_reads) // -(-n_cols // int(chunks[1]))) * cr)
    reads = list(range(0, n_genes, unit))

    with ThreadPoolExecutor(max_workers=1) as pool, ThreadPoolExecutor(max_workers=n_threads) as io_pool:
        def read(a0):
            a1 = min(n_genes, a0 + unit)
            if decode is not None and n_threads > 1:
                return _read_rows(decode, a0, a1, io_pool)
            with _H5_LOCK:
                return np.ascontiguousarray(matrix[a0:a1, :], dtype=np.float32)

        fut = pool.submit(read, reads[0])
        next_read = 1
        buf, buf_start, buf_end = None, 0, 0  # rows buf_start:buf_end of the matrix, already read
        for g0 in range(0, n_genes, rows):
            g1 = min(n_genes, g0 + rows)
            if buf is not None and g0 > buf_start:
                buf, buf_start = buf[g0 - buf_start:], g0
            while buf_end < g1:
                blk = fut.result()
                if next_read < len(reads):
                    fut = pool.submit(read, reads[next_read])
                    next_read += 1
                buf = blk if buf is None or buf.shape[0] == 0 else np.concatenate([buf, blk])
                if buf is blk:
                    buf_start = buf_end
                buf_end += blk.shape[0]
            yield g0, g1, buf[g0 - buf_start:g1 - buf_start]


def library_sizes(loom_path: str, input_dataset: str, matrix, n_cells: int) -> np.ndarray:
    """Per-cell library sizes: /col_attrs/_Depth for /matrix, else column sums of the matrix (one extra pass)."""
    lib = None
    if depth_describes_dataset(input_dataset):
        with open_h5_with_retry(loom_path, "r") as f:
            lib = _library_sizes_from_loom(f, n_cells)
    if lib is None:
        lib = _library_sizes_from_matrix(matrix, read_block_rows(matrix, n_cells))
    return lib


def group_stats_stream(
    loom_path: str,
    input_dataset: str,
    code: np.ndarray,
    n_codes: int,
    tau_code: np.ndarray,
    n_tau: int,
    *,
    ranks: bool,
    scales_fn: Callable | None = None,
) -> dict:
    """
    One pass over the gene-chunked sidecar of input_dataset: per-gene statistics for each group of cells.

    code / tau_code: int32 per cell of the loom (-1 = cell not used); groups 0..n_codes-1 / tau categories 0..n_tau-1.
    scales_fn: for count input, called with the open sidecar matrix; returns (divisor, tau_scale), float32 per cell.
               Tested values are then log1p(x / divisor) (scanpy normalize_total(target_sum=1e4) + log1p, in
               float32) and tau values log1p(x * tau_scale). Without it both are the input values.
    Returns float64 arrays: rank, s1, s2, raw, det (n_codes, n_genes), tie (n_genes), tau (n_tau, n_genes), and the
    cell counts n (n_codes) and n_tau (n_tau).
    """
    code = np.ascontiguousarray(code, dtype=np.int32)
    tau_code = np.ascontiguousarray(tau_code, dtype=np.int32)
    kernel = _group_stats_kernel()
    _set_numba_threads()
    with open_chunked_by_gene_matrix(loom_path, input_dataset) as matrix:
        n_genes, n_cells = (int(matrix.shape[0]), int(matrix.shape[1]))
        if code.shape[0] != n_cells or tau_code.shape[0] != n_cells:
            raise ValueError("cell code length does not match the number of cells of the matrix")
        divisor, tau_scale = scales_fn(matrix) if scales_fn is not None else (None, None)
        n_k = np.bincount(code[code >= 0], minlength=n_codes).astype(np.int64)
        out = {key: np.zeros((n_codes, n_genes)) for key in ("rank", "s1", "s2", "raw", "det")}
        out["tie"] = np.zeros(n_genes)
        out["tau"] = np.zeros((n_tau, n_genes))
        rows = read_block_rows(matrix, n_cells, _io_threads())  # each gene is computed alone: any block size
        t0 = time.perf_counter()
        t_compute = 0.0
        for g0, g1, block in iter_gene_blocks(matrix, rows):
            t1 = time.perf_counter()
            work = block
            if divisor is not None:
                work = np.true_divide(block, divisor)
                np.log1p(work, out=work)
            tauv = block
            if tau_scale is not None:
                tauv = np.multiply(block, tau_scale)
                np.log1p(tauv, out=tauv)
            kernel(block, work, tauv, code, n_k, tau_code, ranks,
                   out["rank"][:, g0:g1], out["tie"][g0:g1], out["s1"][:, g0:g1], out["s2"][:, g0:g1],
                   out["raw"][:, g0:g1], out["det"][:, g0:g1], out["tau"][:, g0:g1])
            t_compute += time.perf_counter() - t1
        _perf_log(
            f"[de_perf] group stats pass: {time.perf_counter() - t0:.1f}s (compute {t_compute:.1f}s) "
            f"genes={n_genes} cells={n_cells} groups={n_codes} tau_groups={n_tau} ranks={ranks} gene_block={rows}"
        )
    out["n"] = n_k
    out["n_tau"] = np.bincount(tau_code[tau_code >= 0], minlength=n_tau).astype(np.int64)
    return out
