"""One local solve using the installed reference environment.

Private little-endian pipe format. A uint64 proposal count precedes rows in
canonical order. Each row has a uint64 source and degree, then that many
(uint64 earlier index, binary64 displacement) edges. The response is one
uint64 anchor per proposal or a single failure byte. EOF ends each message.
Only exit zero validates the pipe. A failed send reports its failure via exit status.
Only graph ordinals and costs cross the boundary.
"""

import math
import os
import struct
import subprocess
import sys
import warnings

from ._session import (
    _LaunchResourceLimit, _SolverLimit, _WorkerResourceLimit, _dependency_kind, _resource_kind,
)


_INDEX = struct.Struct("<Q")
_ROW = struct.Struct("<QQ")
_EDGE = struct.Struct("<Qd")
_RESOURCE_REPLIES = {"memory": b"M", "unspecified": b"R"}
_DEPENDENCY_REPLIES = {"runtime": b"I", "dependency": b"D"}
# Application-specific Windows statuses, separate from ordinary exits and NTSTATUS.
_DELIVERY_EXITS = {
    b"M": 0x2047464D, b"R": 0x20474652, b"L": 0x2047464C, b"F": 0x20474646,
    b"I": 0x20474649, b"D": 0x20474644,
}
_EXIT_REPLIES = {code: reply for reply, code in _DELIVERY_EXITS.items()}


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


def _abort(child):
    """Report whether our process and both ends of the transfer settled."""
    try:
        child.kill()
    except BaseException:
        # A failed kill can race natural exit. Still check for EOF and exit.
        pass
    try:
        # Join the original Windows pipe threads, including through a venv
        # redirector. Never resend the graph or wait indefinitely on a failed kill.
        child.communicate(timeout=1)
        return True
    except BaseException:
        # Reap the launcher if possible. Its exit cannot prove that a failed
        # drain joined the transfer threads. Leave their streams to them:
        # a synchronous close could block indefinitely on a buffer lock.
        child.wait(timeout=1)
        return False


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
        reply = _RESOURCE_REPLIES.get(_resource_kind(error))
        if reply is None:
            raise
        if reply == b"R":
            raise _LaunchResourceLimit from None
        return reply
    # Successful communicate closes both pipes and reaps the process. Avoid
    # Popen.__exit__ on failure: it can block in wait or raise during close.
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
        try:
            settled = _abort(child)
        except BaseException:
            settled = False
        if not settled:
            try:
                # A relative filename lets the formatter quote a caller's file.
                warnings.warn_explicit("Assignment worker cleanup incomplete", RuntimeWarning,
                                       "<assignment>", 1)
            except BaseException:
                # Even a raising warning handler is secondary to the original error.
                pass
        raise
    check()
    if child.returncode:
        # A failed flush can leave even a complete, plausible partition in the pipe.
        if child.returncode in _EXIT_REPLIES:
            return _EXIT_REPLIES[child.returncode]
        # Loader failures can precede Python startup. Match only known
        # NTSTATUS values, never ordinary exit codes as Win32 errors.
        status = child.returncode & 0xFFFFFFFF
        if status in (
            0xC0000135,  # STATUS_DLL_NOT_FOUND
            0xC0000138,  # STATUS_ORDINAL_NOT_FOUND
            0xC0000139,  # STATUS_ENTRYPOINT_NOT_FOUND
        ):
            return b"D"
        if status in (
            0xC0000044,  # STATUS_QUOTA_EXCEEDED
            0xC000009A,  # STATUS_INSUFFICIENT_RESOURCES
        ):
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
    if output == b"I":
        raise ImportError
    if output == b"D":
        raise FileNotFoundError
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
    except Exception as error:
        reply = (_RESOURCE_REPLIES.get(_resource_kind(error))
                 or _DEPENDENCY_REPLIES.get(_dependency_kind(error), b"F"))
    try:
        stream = sys.stdout.buffer
        if stream.write(reply) != len(reply):
            raise OSError  # A prefix cannot safely be retried or extended.
        stream.flush()
    except Exception as error:
        # Keep an earlier solve failure primary. Skip shutdown's implicit retry,
        # which could append bytes or replace this exit status with 120.
        if len(reply) != 1:
            reply = _RESOURCE_REPLIES.get(_resource_kind(error), b"F")
        os._exit(_DELIVERY_EXITS[reply])
