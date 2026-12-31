"""Optional synchronous CUDA branch products. Never import or configure torch."""

import os
import sys
from asyncio import CancelledError as AsyncCancelledError
from concurrent.futures import CancelledError

from ._session import _release_tracebacks


def _require_runtime(torch, index):
    if (
        torch is not sys.modules.get("torch")
        or str(torch.__version__) != "2.16.0+cu132" or torch.version.cuda != "13.2"
        or torch.backends.cuda.matmul.fp32_precision != "ieee"
        or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") != "0"
        or os.environ.get("NVIDIA_TF32_OVERRIDE", "0") != "0"
        or not torch.cuda.is_available() or index >= torch.cuda.device_count()
    ):
        raise RuntimeError


def _require_matrix(tensor, torch, device, shape):
    if tensor.device != device or tensor.dtype != torch.float32 or tensor.shape != shape:
        raise RuntimeError


def _settle(stream, dispatch):
    """Only a successful stream wait can leave a dispatch eligible for retry."""
    try:
        stream.synchronize()
    except BaseException as cleanup:
        last = cleanup
        try:
            # One independent fence on the captured stream can still drain
            # queued work. It cannot turn a failed wait into a retry signal.
            stream.record_event().synchronize()
        except (Exception, AsyncCancelledError) as fence:
            last = fence
        if not isinstance(cleanup, (Exception, AsyncCancelledError)):
            raise
        if not isinstance(dispatch, (Exception, AsyncCancelledError)):
            _release_tracebacks(last)
            return  # The caller re-raises the original process interruption.
        # Keep both failures reachable for a single traceback release at
        # the outer handler. A second release could erase caller history.
        if any(isinstance(error, (CancelledError, AsyncCancelledError))
               for error in (dispatch, cleanup, last)):
            raise CancelledError from last
        raise RuntimeError from last


def discover(index):
    """Bind the concrete device only after a known matrix product returns on it."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None

    def products(query, rows, check):
        try:
            check()
            _require_runtime(torch, index)
            device = torch.device("cuda", index)
            left = torch.tensor(rows, device=device, dtype=torch.float32)
            check()
            right = torch.tensor([(x,) for x in query], device=device, dtype=torch.float32)
            check()
            _require_matrix(left, torch, device, (len(rows), len(query)))
            _require_matrix(right, torch, device, (len(query), 1))
            # A caller probe can change precision settings between transfers.
            _require_runtime(torch, index)
            stream = torch.cuda.current_stream(device)
            try:
                with torch.autocast("cuda", enabled=False):
                    result = torch.mm(left, right)
                _require_matrix(result, torch, device, (len(rows), 1))
                # Finish the blocking copy before handing control to a probe.
                values = result.tolist()
            except BaseException as dispatch:
                # Dispatch can enqueue work even when no result reaches us.
                _settle(stream, dispatch)
                raise
            # The caller must validate the full column before a retryable probe.
            if len(values) != len(rows) or any(type(value) is not float for (value,) in values):
                raise RuntimeError
            return [value for (value,) in values]
        except torch.OutOfMemoryError as error:
            _release_tracebacks(error)
        # Leave the handler before signalling the shared block retry.
        raise MemoryError

    try:
        if products((.5, -.25), [(1., 0.), (0., 1.)], lambda: None) == [.5, -.25]:
            return products
    except (Exception, AsyncCancelledError) as error:
        _release_tracebacks(error)
    return None
