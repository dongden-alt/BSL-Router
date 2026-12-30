"""Regression: FEL JSONL writer survives event-loop changes (CI Py3.11 red).

Live CI failure (2026-12-30, v1.2.2 full suite): the module-global
``_fel_queue`` lazily bound to the FIRST TestClient loop and was never
rebuilt, while ``_ensure_fel_writer`` recreated only the drain task.
Every later loop's writer died on ``await _fel_queue.get()`` with
``RuntimeError: <Queue ...> is bound to a different event loop`` and
enqueued events were silently eaten. Fix: rebuild queue + task together
whenever the loop changed. Invariants kept: capped file, drop-on-full,
off-loop writes, fail-silent.
"""
import asyncio
import json

import app.middleware.fel_wiring as felw


def test_writer_survives_loop_change_and_drains(tmp_path, monkeypatch):
    monkeypatch.setattr(felw, "FEL_LOG_PATH", str(tmp_path / "fel_events.jsonl"))
    monkeypatch.setattr(felw, "_fel_queue", None)
    monkeypatch.setattr(felw, "_fel_writer_task", None)

    async def _one_turn(tag: str):
        felw._ensure_fel_writer()
        felw._fel_line({"kind": "loop_turn", "tag": tag})
        # Let the drain task dequeue + off-loop write before the loop closes.
        for _ in range(20):
            await asyncio.sleep(0.01)
            if felw._fel_queue is not None and felw._fel_queue.empty():
                await asyncio.sleep(0.02)
                break

    # Three sequential loops emulate three TestClient requests.
    for tag in ("a", "b", "c"):
        asyncio.run(_one_turn(tag))

    lines = (tmp_path / "fel_events.jsonl").read_text(encoding="utf-8").splitlines()
    tags = [json.loads(l)["tag"] for l in lines if l.strip()]
    assert tags == ["a", "b", "c"], tags


def test_queue_rebuilt_with_writer_on_loop_change(tmp_path, monkeypatch):
    monkeypatch.setattr(felw, "FEL_LOG_PATH", str(tmp_path / "fel_events.jsonl"))
    monkeypatch.setattr(felw, "_fel_queue", None)
    monkeypatch.setattr(felw, "_fel_writer_task", None)

    seen = []

    async def _turn():
        felw._ensure_fel_writer()
        loop = asyncio.get_running_loop()
        assert felw._fel_writer_task.get_loop() is loop
        # Stop the drain task so the probe below owns the queue exclusively.
        felw._fel_writer_task.cancel()
        # The queue must be usable from THIS loop: put/get must not raise
        # the cross-loop RuntimeError even though a previous loop created
        # the original queue object.
        felw._fel_queue.put_nowait({"kind": "probe"})
        rec = await asyncio.wait_for(felw._fel_queue.get(), timeout=1.0)
        assert rec == {"kind": "probe"}
        seen.append(id(felw._fel_queue))

    asyncio.run(_turn())
    asyncio.run(_turn())
    assert len(seen) == 2 and seen[0] != seen[1], "queue must be rebuilt per loop"


def test_no_loop_falls_back_to_direct_write(tmp_path, monkeypatch):
    monkeypatch.setattr(felw, "FEL_LOG_PATH", str(tmp_path / "fel_events.jsonl"))
    felw._fel_line({"kind": "cli_probe"})
    raw = (tmp_path / "fel_events.jsonl").read_text(encoding="utf-8")
    assert "cli_probe" in raw