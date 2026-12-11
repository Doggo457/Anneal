"""Unsloth's offloaded layer checkpoints in memory-mapped files on disk instead of in RAM (train cfg offload_dir).

Unsloth's offloaded gradient checkpointing copies each checkpointed layer's input (one hidden state per token,
5,120 bf16 values, so about 640 KiB a token over 64 layers) into host buffers during the forward and copies it back
for the recompute. On the EVO-X2 those host buffers sit in the same 64 GB as everything else: about 7.5 GiB for a
12,288-token row and 15 GiB for 24,576. install() makes every host buffer a memory-mapped file in one folder, so
Windows can write the pages to the SSD and drop them instead of keeping them in RAM or in the commit charge.

The bytes written and read back are the same bytes the RAM buffers held (Unsloth's own copy code is untouched), so
the training maths is unchanged; only where the saved inputs wait between forward and backward changes. Mapped
buffers are pageable, so the copies are synchronous, as with UNSLOTH_DISABLE_PINNED_MEMORY=1.

Call install() after `import unsloth` and before the model is loaded: Unsloth makes its first 200 host buffers
during from_pretrained.
"""
import atexit
import itertools
import operator
import os
import shutil

import numpy as np

_state = {"folder": None, "pending": [], "made": 0, "bytes": 0}


def _remove_pending():
    """Delete the files of buffers that were replaced; Windows refuses while a mapping is still open."""
    keep = []
    for path in _state["pending"]:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError:
            keep.append(path)
    _state["pending"] = keep


def mapped_buffer(folder, numel, dtype, counter):
    """A CPU tensor of numel elements of dtype whose storage is a memory-mapped file in folder."""
    import torch
    itemsize = torch.empty(0, dtype=dtype).element_size()
    nbytes = max(int(numel), 1) * itemsize
    path = os.path.join(folder, f"slot{next(counter):06d}.bin")
    arr = np.memmap(path, dtype=np.uint8, mode="w+", shape=(nbytes,))
    t = torch.from_numpy(arr).view(dtype)  # shares the mapping; numpy keeps it open while t lives
    t._anneal_offload_path = path
    t._unsloth_is_pinned = False           # unsloth_zoo HOST_PINNED_ATTR: pageable, so copies stay synchronous
    _state["made"] += 1
    _state["bytes"] += nbytes
    return t


def install(folder):
    """Point unsloth_zoo's host-buffer makers at memory-mapped files in folder/pidN (emptied first)."""
    import unsloth_zoo.gradient_checkpointing as gc

    folder = os.path.join(os.path.abspath(folder), f"pid{os.getpid()}")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    counter = itertools.count()

    def new_host_buffer(numel, dtype):
        _remove_pending()
        return mapped_buffer(folder, numel, dtype, counter)

    def grow_host_buffer(buffer, new_size):
        if operator.le(new_size, buffer.numel()):
            return buffer
        # A buffer that Unsloth shrank (reset_unsloth_gradient_checkpointing_buffers resizes to its first size)
        # still holds its whole file: view the bytes again rather than making another file.
        if operator.ge(buffer.untyped_storage().nbytes(), new_size * buffer.element_size()):
            return buffer.set_(buffer.untyped_storage(), 0, (int(new_size),))
        old = getattr(buffer, "_anneal_offload_path", None)
        fresh = mapped_buffer(folder, new_size, buffer.dtype, counter)
        if old:
            _state["pending"].append(old)  # deleted once Unsloth has dropped the old buffer
        _remove_pending()
        return fresh

    gc._new_host_buffer = new_host_buffer
    gc._grow_host_buffer = grow_host_buffer
    _state["folder"] = folder
    atexit.register(shutil.rmtree, folder, True)
    return folder


def report():
    """What install() has made so far, for the run log."""
    folder = _state["folder"]
    on_disk = 0
    if folder and os.path.isdir(folder):
        on_disk = sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder))
    return {"folder": folder, "buffers_made": _state["made"], "bytes_made": _state["bytes"],
            "bytes_on_disk": on_disk, "files_waiting_to_delete": len(_state["pending"])}
