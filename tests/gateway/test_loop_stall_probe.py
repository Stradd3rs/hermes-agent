"""The stall probe names the Python function a blocked event loop is in, once per stall."""

from __future__ import annotations

import asyncio
import logging
import threading
import time

from gateway.loop_stall_probe import start_loop_stall_probe, stall_threshold_from_config


def _run_loop_with_probe(tmp_path, threshold_s, block_s):
    """A real loop on its own thread blocks in ``blocked_on_a_lock_marker`` for ``block_s``."""
    dump = tmp_path / "stall.log"
    ready, done = threading.Event(), threading.Event()
    state: dict = {}

    def blocked_on_a_lock_marker() -> None:  # the frame the report has to name
        time.sleep(block_s)  # health: allow HX013 -- a loop blocked for a set time IS the behaviour under test

    def drive() -> None:
        loop = asyncio.new_event_loop()
        state["probe"] = start_loop_stall_probe(loop, threshold_s=threshold_s, dump_path=dump)
        ready.set()
        loop.call_later(0.2, blocked_on_a_lock_marker)
        loop.call_later(0.2 + block_s + 1.5, loop.stop)  # long enough for a tick to follow the stall
        loop.run_forever()
        state["probe"].stop()
        loop.close()
        done.set()

    thread = threading.Thread(target=drive, daemon=True, name="test-loop")
    thread.start()
    assert ready.wait(5.0)
    assert done.wait(15.0)
    return state["probe"], dump


def test_a_blocked_loop_is_reported_with_the_function_it_is_in(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="gateway.loop_stall_probe")
    probe, dump = _run_loop_with_probe(tmp_path, threshold_s=0.3, block_s=1.5)
    assert probe.stalls == 1  # once per stall, not once per poll
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "blocked_on_a_lock_marker" in text
    assert "recovered after a stall" in text
    written = dump.read_text()
    assert "blocked_on_a_lock_marker" in written and "monitored gateway loop thread stack" in written


def test_a_loop_that_keeps_ticking_is_never_reported(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="gateway.loop_stall_probe")
    probe, dump = _run_loop_with_probe(tmp_path, threshold_s=0.8, block_s=0.0)
    assert probe.stalls == 0
    assert not dump.exists()


def test_threshold_zero_turns_it_off_and_config_is_read(tmp_path):
    loop = asyncio.new_event_loop()
    try:
        assert start_loop_stall_probe(loop, threshold_s=0, dump_path=tmp_path / "x.log") is None
    finally:
        loop.close()
    assert stall_threshold_from_config({"gateway": {"loop_stall_threshold_s": 7}}) == 7.0
    assert stall_threshold_from_config({}) == 3.0
    assert stall_threshold_from_config({"gateway": {"loop_stall_threshold_s": "junk"}}) == 3.0
