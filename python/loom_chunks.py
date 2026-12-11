"""Threaded reading and writing of whole HDF5 chunks of a Loom dataset, shared by the v8 scripts that stream large
matrices (normalize, scaling, hvg, pca, heatmap and the DE gene-chunked copy).

h5py runs its filter pipeline (gzip) under its global lock, so h5py slicing decompresses on one core. Here a chunk's
stored bytes are read with read_direct_chunk and inflated with zlib, which releases the GIL: threads then decompress
in parallel. Writing goes the other way: chunks are deflated in threads and written raw with write_direct_chunk.

Every h5py call takes H5_LOCK, h5py's own global lock (phil). With a separate lock, read_direct_chunk could run during
another thread's h5py call and fail, and a failed read must never be taken for a chunk that was never written: that
would silently return the fill value (zeros) for stored data.
"""
from __future__ import annotations

import threading
import zlib

import h5py
import numpy as np

try:
    from h5py._objects import phil as H5_LOCK
except ImportError:  # pragma: no cover - h5py always has it; a private lock is the fallback
    H5_LOCK = threading.RLock()


def chunk_decoder(ds: h5py.Dataset):
    """decode(offset) -> the chunk of ds starting at offset, as an array of the chunk shape (edge chunks padded).

    None when the dataset is not chunked, not a little-endian number, or uses filters other than deflate (optionally
    after shuffle): the caller then reads with h5py slicing. A chunk that was never written gives the fill value; a
    stored chunk that cannot be read raises. The geometry is attached to the function (ds_shape, chunks, dtype) so
    that threads need no h5py call."""
    with H5_LOCK:
        if ds.chunks is None or ds.dtype.kind not in "fiu" or ds.dtype.byteorder == ">":
            return None
        dcpl = ds.id.get_create_plist()
        filters = [dcpl.get_filter(i)[0] for i in range(dcpl.get_nfilters())]
        if filters not in ([], [h5py.h5z.FILTER_DEFLATE], [h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE]):
            return None
        dsid, ds_shape, shape, dtype, fill = ds.id, tuple(ds.shape), tuple(ds.chunks), ds.dtype, ds.fillvalue
    nbytes = int(np.prod(shape)) * dtype.itemsize

    def decode(offset):
        with H5_LOCK:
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


def deflate_chunks(blk: np.ndarray, r_off: int, c_off: int, chunks: tuple, dtype, level: int) -> list:
    """Stored chunks of out[r_off:r_off + rows, c_off:c_off + cols] = blk (r_off, c_off on chunk boundaries; the block
    ends on a chunk boundary or at the dataset edge): [(offset, bytes, filter_mask)], deflated as HDF5's gzip filter
    does. Edge chunks are zero-padded to the full chunk shape, as HDF5 stores them; a chunk that does not shrink is
    stored raw with filter_mask 1, as the optional gzip filter of h5py does."""
    cr, cc = chunks
    n_r, n_c = blk.shape
    tile = np.empty((cr, cc), dtype=dtype)
    res = []
    for r0 in range(0, n_r, cr):
        r1 = min(r0 + cr, n_r)
        for k0 in range(0, n_c, cc):
            k1 = min(k0 + cc, n_c)
            if r1 - r0 < cr or k1 - k0 < cc:
                tile.fill(0)
            tile[:r1 - r0, :k1 - k0] = blk[r0:r1, k0:k1]
            data = zlib.compress(tile, level)
            res.append(((r_off + r0, c_off + k0), data, 0) if len(data) < tile.nbytes else ((r_off + r0, c_off + k0), tile.tobytes(), 1))
    return res


def write_chunks(ds: h5py.Dataset, chunks: list) -> None:
    """Write [(offset, bytes, filter_mask)] from deflate_chunks into ds."""
    with H5_LOCK:
        for off, data, mask in chunks:
            ds.id.write_direct_chunk(off, data, filter_mask=mask)
