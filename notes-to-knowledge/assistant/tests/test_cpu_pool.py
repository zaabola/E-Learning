"""CPU pool (spawn mode): children must never re-run the parent's __main__ script.

Streamlit runs the page script as a module named __main__ whose __file__ is the page. With plain spawn,
every pool child re-imports that file as __mp_main__ and re-runs the whole page (found in P1-T11).
"""

import os
import sys
import types
from pathlib import Path

from assistant.core.runtime import cpu_pool


def test_children_do_not_rerun_main_script(tmp_path, monkeypatch):
    marker = tmp_path / "rerun.txt"
    script = tmp_path / "fake_page.py"
    script.write_text(f"open({str(marker)!r}, 'a').write('ran\\n')\n", encoding="utf-8")
    fake_main = types.ModuleType("__main__")
    fake_main.__file__ = str(script)
    fake_main.__spec__ = None
    cpu_pool.shutdown()
    monkeypatch.setitem(sys.modules, "__main__", fake_main)
    try:
        pids = {cpu_pool.get_pool().submit(os.getpid).result(timeout=60) for _ in range(4)}
    finally:
        cpu_pool.shutdown()
    assert pids and os.getpid() not in pids
    assert not marker.exists(), "a pool child re-ran the parent's __main__ script"
    assert sys.modules["__main__"] is fake_main           # restored after starting the children


def test_pool_is_shared_and_recreated_after_shutdown():
    a = cpu_pool.get_pool()
    assert cpu_pool.get_pool() is a
    cpu_pool.shutdown()
    b = cpu_pool.get_pool()
    assert b is not a
    assert b.submit(Path.cwd).result(timeout=60) == Path.cwd()
