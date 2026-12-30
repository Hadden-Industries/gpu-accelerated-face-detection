"""One local solve using the installed reference environment.

Private little-endian pipe format. A uint64 proposal count precedes rows in
canonical order. Each row has a uint64 source and degree, then that many
(uint64 earlier index, binary64 displacement) edges. The response is one
uint64 anchor per proposal or a single failure byte. EOF ends each message.
Only graph ordinals and costs cross the boundary.
"""

import errno
import math
import struct
import subprocess
import sys

from ._session import _LaunchResourceLimit, _SolverLimit, _WorkerResourceLimit


_INDEX = struct.Struct("<Q")
_ROW = struct.Struct("<QQ")
_EDGE = struct.Struct("<Qd")


def _request(sources, matches, check):
    """Preserve the exact measured edge costs and their insertion order."""
    data = bytearray(_INDEX.pack(len(sources)))
    for source, edges in zip(sources, matches, strict=True):
        check()
        data.extend(_ROW.pack(source, len(edges)))
        for earlier, cost in edges.items():
            check()
            data.extend(_EDGE.pack(earlier, cost))
    return bytes(data)


def _resource_reply(error: OSError) -> bytes | None:
    """Use the same bounded resource signals at process creation and inside the worker."""
    # Prefer the native code over Python's lossy errno translation.
    code = getattr(error, "winerror", None)
    if code == 1450:  # ERROR_NO_SYSTEM_RESOURCES does not identify the resource.
        return b"R"
    # Allocation, pool, working set, pagefile and commit limits.
    if code in (8, 14, 1451, 1452, 1453, 1454, 1455) or (
        code is None and error.errno == errno.ENOMEM
    ):
        return b"M"
    return None


def _exchange(data, check):
    """Poll during pipe transfer, interpreter startup and opaque solver calls."""
    check()
    try:
        child = subprocess.Popen(
            [sys.executable, "-I", "-B", "-m", "gpu_accelerated_face_detection._assignment_worker"],
            close_fds=True, shell=False, creationflags=subprocess.CREATE_NO_WINDOW,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
    except OSError as error:
        reply = _resource_reply(error)
        if reply is None:
            raise
        if reply == b"R":
            raise _LaunchResourceLimit from None
        return reply
    with child:
        try:
            while True:
                check()
                try:
                    # A responsiveness interval, never a search deadline.
                    output, _ = child.communicate(data, timeout=.05)
                    break
                except subprocess.TimeoutExpired:
                    data = None  # The original transfer is still in progress.
        except BaseException:
            # Include cancellation, KeyboardInterrupt and broken transports.
            # Drain to EOF even through a Windows venv redirector, then reap.
            child.kill()
            child.communicate()
            raise
        check()
        if child.returncode:
            # Loader failures can precede Python startup. Match only known
            # NTSTATUS values, never ordinary exit codes as Win32 errors.
            status = child.returncode & 0xFFFFFFFF
            if status == 0xC000009A:  # STATUS_INSUFFICIENT_RESOURCES
                return b"R"
            if status in (
                0xC0000007,  # STATUS_PAGEFILE_QUOTA
                0xC0000017,  # STATUS_NO_MEMORY
                0xC00000A1,  # STATUS_WORKING_SET_QUOTA
                0xC000012C,  # STATUS_PAGEFILE_QUOTA_EXCEEDED
                0xC000012D,  # STATUS_COMMITMENT_LIMIT
                0xC00002C8,  # STATUS_COMMITMENT_MINIMUM
            ):
                return b"M"
            raise RuntimeError
        return output


def solve(sources, matches, check):
    """Accept only a complete partition of this call's compatibility graph."""
    check()
    output = _exchange(_request(sources, matches, check), check)
    if output == b"L":
        raise _SolverLimit
    if output == b"M":
        raise MemoryError
    if output == b"R":
        raise _WorkerResourceLimit
    if len(output) != len(sources) * _INDEX.size:
        raise ValueError
    groups = {}
    for member, (anchor,) in enumerate(_INDEX.iter_unpack(output)):
        check()
        if anchor == member:
            groups[anchor] = [member]
        else:
            group = groups.get(anchor)
            if group is None or any(peer not in matches[member] for peer in group):
                raise ValueError
            group.append(member)
    check()
    return groups


def _run(stream):
    """Read exactly one graph and apply the same assignment as the inline path."""
    from ._association import _components, _partition

    count, = _INDEX.unpack(stream.read(_INDEX.size))
    sources, matches = [], []
    for member in range(count):
        source, degree = _ROW.unpack(stream.read(_ROW.size))
        if degree > member or (sources and source < sources[-1]):
            raise ValueError
        edges = {}
        for _ in range(degree):
            earlier, cost = _EDGE.unpack(stream.read(_EDGE.size))
            if (earlier >= member or sources[earlier] >= source or earlier in edges
                    or not math.isfinite(cost) or cost < 0):
                raise ValueError
            edges[earlier] = cost
        sources.append(source)
        matches.append(edges)
    if stream.read(1):
        raise ValueError

    def check():
        """The parent owns cancellation for the entire worker lifetime."""

    groups = _partition(sources, matches, _components(matches, check), check)
    anchors = [None] * count
    for anchor, group in groups.items():
        for member in group:
            if anchors[member] is not None:
                raise ValueError
            anchors[member] = anchor
    return struct.pack(f"<{count}Q", *anchors)


if __name__ == "__main__":
    try:
        reply = _run(sys.stdin.buffer)
    except _SolverLimit:
        reply = b"L"
    except MemoryError:
        reply = b"M"
    except OSError as error:
        reply = _resource_reply(error) or b"F"
    except Exception:
        reply = b"F"
    sys.stdout.buffer.write(reply)
