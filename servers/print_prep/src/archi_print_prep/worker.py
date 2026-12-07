"""Run one tool call in a child process.

Why not a thread: manifold3d keeps Python's global interpreter lock (GIL) through each native call, and one union
can take minutes. A tool in a worker thread then stalls every other thread of the server: the event loop that reads
requests and sends progress, and every other call, which ran 10-50 times slower than on its own. A call that the
client had given up on kept running as well, and nothing could stop it inside a native call.

In a child process each call has its own interpreter, GIL and memory, and the memory goes back to the system when
the call ends. The server can stop a child at once: when the client cancels, or when it overruns ARCHI_MAX_SECONDS
inside a step that no deadline check can interrupt.

The child talks over its own pipes, never the server's stdio:
- the parent writes one request to the child's stdin: 8 bytes of length (little-endian), then a pickle of
  {"sys_path", "module", "name", "args"}. It keeps stdin open after that;
- anything more on stdin, or stdin closing (the parent closed it, or died), cancels the call: Deadline.check()
  raises at its next check;
- the child writes one reply to stdout: REPLY_MARK, 8 bytes of length, then a pickle of ("ok", ToolOutput) or
  ("error", is_archi_error, type name, message). Whatever the tool prints, from Python or native code, goes to
  stderr instead.
"""

from __future__ import annotations

import importlib
import os
import pickle
import subprocess
import sys
import threading
import traceback
from typing import Any, Callable

REPLY_MARK = b"\x00ARCHI-REPLY\x00"
# -I: no current folder, user site or PYTHON* variables on the path; the parent's own path comes with the request
BOOTSTRAP = ("import sys, pickle\n"
             "r = sys.stdin.buffer\n"
             "request = pickle.loads(r.read(int.from_bytes(r.read(8), 'little')))\n"
             "sys.path[:] = request['sys_path']\n"
             "from archi_print_prep.worker import serve\n"
             "serve(request)\n")


class WorkerError(Exception):
    """A tool failed in the child with an error other than ArchiError; keeps the original type name."""

    def __init__(self, type_name: str, message: str):
        super().__init__(message)
        self.type_name = type_name


def importable(fn: Callable[..., Any]) -> bool:
    """True when a child process can import fn by its module and name (not a local function or a lambda)."""
    module, name = getattr(fn, "__module__", None), getattr(fn, "__qualname__", "")
    if not module or not name or "." in name or "<" in name:
        return False
    try:
        return getattr(importlib.import_module(module), name, None) is fn
    except Exception:  # noqa: BLE001
        return False


class Child:
    """One tool call in its own process. result() blocks until it ends, so call it from a worker thread."""

    def __init__(self, fn: Callable[..., Any], args: dict[str, Any]):
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0  # no console flashing up
        self.proc = subprocess.Popen([sys.executable, "-I", "-c", BOOTSTRAP], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, creationflags=flags)
        self.stopped: str | None = None
        self._lock = threading.Lock()
        request = pickle.dumps({"sys_path": [p for p in sys.path if p], "module": fn.__module__,
                                "name": fn.__qualname__, "args": args}, protocol=pickle.HIGHEST_PROTOCOL)
        try:
            self.proc.stdin.write(len(request).to_bytes(8, "little") + request)
            self.proc.stdin.flush()
        except OSError:  # the child died at once; result() says so
            pass

    @property
    def pid(self) -> int:
        return self.proc.pid

    def running(self) -> bool:
        return self.proc.poll() is None

    def result(self) -> Any:
        raw = self.proc.stdout.read()
        code = self.proc.wait()
        at = raw.find(REPLY_MARK)
        if at < 0:
            if self.stopped:
                from .config import ArchiError

                raise ArchiError(self.stopped)
            raise WorkerError("WorkerExit", f"the worker process ended without a result (exit code {code})")
        start = at + len(REPLY_MARK) + 8
        size = int.from_bytes(raw[at + len(REPLY_MARK):start], "little")
        reply = pickle.loads(raw[start:start + size])
        if reply[0] == "ok":
            return reply[1]
        _, archi, type_name, message = reply
        if archi:
            from .config import ArchiError

            raise ArchiError(message)
        raise WorkerError(type_name, message)

    def cancel(self) -> None:
        """Ask the call to stop at its next deadline check."""
        with self._lock:
            try:
                self.proc.stdin.close()
            except OSError:
                pass

    def kill(self, reason: str) -> None:
        """Stop the process now; result() then raises ArchiError(reason), unless the call had already finished."""
        with self._lock:
            if self.running():
                self.stopped = reason
                self.proc.kill()

    def stop(self, grace_s: float, reason: str) -> None:
        """Cancel, and kill the process if it is still running grace_s later."""
        self.cancel()
        if self.running():
            timer = threading.Timer(grace_s, self.kill, args=(reason,))
            timer.daemon = True
            timer.start()


# ----------------------------------------------------------------------------- in the child


class StdinCancel:
    """Set once anything arrives on stdin or it closes. Polled without blocking, so it needs no thread: on Windows
    a thread waiting in a read on a pipe blocks other work on that pipe, and the call never finished."""

    def __init__(self, fd: int = 0):
        self.fd = fd
        self._set = False

    def is_set(self) -> bool:
        if not self._set:
            try:
                if sys.platform == "win32":
                    import _winapi
                    import msvcrt

                    available, _ = _winapi.PeekNamedPipe(msvcrt.get_osfhandle(self.fd), 0)
                    self._set = available > 0
                else:
                    import select

                    self._set = bool(select.select([self.fd], [], [], 0)[0])
            except OSError:  # the parent closed its end, or died
                self._set = True
        return self._set

    def set(self) -> None:
        self._set = True


def serve(request: dict[str, Any]) -> None:
    """Run the requested tool and write its reply; called by BOOTSTRAP in the child."""
    reply = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    try:  # from now on fd 1 is stderr, so nothing the tool prints can mix into the reply
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
    except (OSError, AttributeError, ValueError):
        sys.stdout = open(os.devnull, "w")  # noqa: SIM115 - lives as long as the process
    cancel = StdinCancel(sys.stdin.fileno())

    from . import config

    config.set_cancel_event(cancel)
    try:
        fn = getattr(importlib.import_module(request["module"]), request["name"])
        message: tuple = ("ok", fn(**request["args"]))
    except BaseException as exc:  # noqa: BLE001 - everything goes back to the parent
        archi = isinstance(exc, config.ArchiError)
        if not archi:
            traceback.print_exc()
        message = ("error", archi, type(exc).__name__, str(exc))
    try:
        data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:  # noqa: BLE001
        data = pickle.dumps(("error", False, type(exc).__name__, f"the result could not be sent back: {exc}"))
    reply.write(REPLY_MARK + len(data).to_bytes(8, "little") + data)
    reply.flush()
    sys.stderr.flush()
    # leave at once: a normal shutdown would wait on the stdin watcher's lock, and the parent has what it needs
    os._exit(0)
