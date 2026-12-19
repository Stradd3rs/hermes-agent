"""Name the code that blocks the gateway event loop, while it is still blocked.

The liveness watchdog (``shutdown_watchdog``) only dumps stacks when it kills the gateway, after
three missed 10 s probes. A stall of 3 to 30 s that ends on its own therefore leaves no Python
stack anywhere, only native frames from an external sampler. This probe closes that gap: a tick
on the loop stamps a clock, and a daemon thread that sees the stamp go stale by
``threshold_s`` writes the loop thread's Python stack (and every other thread's) once, then notes
when the loop recovers. It never touches the loop, the store or a lock the loop could hold.

Config (``config.yaml``): ``gateway.loop_stall_threshold_s`` (default 3.0, ``0`` turns it off).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Optional

from agent.memory_provider import spawn_context_thread
from gateway.shutdown_watchdog import _format_loop_thread_section, _format_thread_stacks, _home

logger = logging.getLogger(__name__)

DEFAULT_LOOP_STALL_THRESHOLD_S = 3.0
_TICK_INTERVAL_S = 0.5
_STALL_LOG_RELATIVE = ("logs", "gateway-loop-stall.log")
# One stall report is a few KB; past this the file stops growing (the warning line still logs).
_STALL_LOG_MAX_BYTES = 5 * 1024 * 1024
_LOG_TAIL_FRAMES = 14


def get_loop_stall_log_path(home: Optional[Path] = None) -> Path:
    return _home(home).joinpath(*_STALL_LOG_RELATIVE)


def _tail(frame: Any, limit: int = _LOG_TAIL_FRAMES) -> str:
    """The innermost ``limit`` frames of *frame* as ``file:line in function`` lines, outermost first."""
    lines: list[str] = []
    while frame is not None and len(lines) < limit:
        code = frame.f_code
        lines.append(f"  {code.co_filename}:{frame.f_lineno} in {code.co_qualname}")
        frame = frame.f_back
    return "\n".join(reversed(lines))


class LoopStallProbe:
    """Tick on the loop, check from a thread. ``stalls`` counts reports made (tests read it)."""

    def __init__(self, loop: asyncio.AbstractEventLoop, *, threshold_s: float, loop_thread_id: int,
                 dump_path: Optional[Path] = None, tick_s: float = _TICK_INTERVAL_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._loop, self._threshold, self._loop_thread_id = loop, threshold_s, loop_thread_id
        # A tick slower than the threshold would report an idle loop as stalled.
        self._dump_path, self._tick_s, self._clock = dump_path, min(tick_s, threshold_s / 4.0), clock
        self._last_tick = clock()
        self._stop = threading.Event()
        self._timer: Optional[asyncio.TimerHandle] = None
        self._reported_at: Optional[float] = None  # tick stamp the open report belongs to
        self.stalls = 0
        self._thread = spawn_context_thread(self._watch, name="gateway-loop-stall-probe")

    # -- loop side ---------------------------------------------------------------------------
    def _tick(self) -> None:
        self._last_tick = self._clock()
        if not self._stop.is_set():
            self._timer = self._loop.call_later(self._tick_s, self._tick)

    def start(self) -> LoopStallProbe:
        self._last_tick = self._clock()
        self._timer = self._loop.call_later(self._tick_s, self._tick)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        timer = self._timer
        if timer is not None:
            with contextlib.suppress(Exception):
                self._loop.call_soon_threadsafe(timer.cancel)

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    # -- watcher thread ----------------------------------------------------------------------
    def _watch(self) -> None:
        poll = max(min(self._threshold / 4.0, 0.5), 0.01)
        while not self._stop.wait(poll):
            try:
                self._check()
            except Exception:  # health: allow BLE001 -- a diagnostic thread must never die or raise
                logger.debug("gateway loop stall probe check failed", exc_info=True)

    def _check(self) -> None:
        last, now = self._last_tick, self._clock()
        if self._reported_at is not None:
            if last != self._reported_at:  # the loop ticked again: the stall is over
                logger.warning("Gateway event loop recovered after a stall of about %.1fs",
                               max(last - self._reported_at, now - self._reported_at))
                self._reported_at = None
            return
        stale = now - last
        if stale < self._threshold:
            return
        self._reported_at = last
        self.stalls += 1
        self._report(stale)

    def _report(self, stale_s: float) -> None:
        frame = sys._current_frames().get(self._loop_thread_id)
        stack = _tail(frame) if frame is not None else "  (loop thread stack unavailable)"
        # Python names the function; the log line is the one an operator greps for.
        logger.warning(
            "Gateway event loop blocked for %.1fs; the loop thread is in (outermost first):\n%s",
            stale_s, stack)
        self._write_dump(stale_s)

    def _write_dump(self, stale_s: float) -> None:
        path = self._dump_path
        if path is None:
            return
        with contextlib.suppress(Exception):
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > _STALL_LOG_MAX_BYTES:
                return
            header = (f"=== loop stalled {stale_s:.1f}s at {datetime.now(UTC).isoformat()}, "
                      f"loop thread {self._loop_thread_id:#x} ===\n")
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(header + _format_loop_thread_section(self._loop_thread_id)
                         + _format_thread_stacks() + "\n")


def start_loop_stall_probe(
    loop: asyncio.AbstractEventLoop, *, threshold_s: float = DEFAULT_LOOP_STALL_THRESHOLD_S,
    dump_path: Optional[Path] = None,
) -> Optional[LoopStallProbe]:
    """Start the probe from the loop thread. ``threshold_s <= 0`` disables it (returns None)."""
    try:
        threshold = float(threshold_s)
    except (TypeError, ValueError):
        threshold = DEFAULT_LOOP_STALL_THRESHOLD_S
    if threshold <= 0:
        return None
    thread_id = getattr(loop, "_thread_id", None)
    if not isinstance(thread_id, int):
        thread_id = threading.get_ident()
    try:
        return LoopStallProbe(loop, threshold_s=threshold, loop_thread_id=thread_id,
                              dump_path=dump_path if dump_path is not None else get_loop_stall_log_path()).start()
    except Exception:
        logger.debug("Failed to start gateway loop stall probe", exc_info=True)
        return None


def stall_threshold_from_config(cfg: Any) -> float:
    """``gateway.loop_stall_threshold_s`` from the raw config mapping; the default when unset."""
    gateway = cfg.get("gateway") if isinstance(cfg, dict) else None
    value = gateway.get("loop_stall_threshold_s") if isinstance(gateway, dict) else None
    if value is None:
        return DEFAULT_LOOP_STALL_THRESHOLD_S
    try:
        return float(value)
    except (TypeError, ValueError):
        return DEFAULT_LOOP_STALL_THRESHOLD_S
