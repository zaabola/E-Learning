"""
Resilient HTTPS tunnel supervisor for Kaggle / Colab servers (`kaggle_tunnel.py`).

Handles transient Cloudflare quick-tunnel API timeouts (`api.trycloudflare.com`),
automatically retries across `--protocol http2` / `--protocol auto`, falls back to
zero-signup SSH HTTPS tunnels (`pinggy.io` on :443, `localhost.run`) when Cloudflare
is degraded, and reconnects automatically if an active tunnel drops — without ever
interrupting the booted GPU server.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from typing import Callable

CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)

CF_URL_RE = re.compile(
    r"https://(?!api\.)[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)+\.trycloudflare\.com"
)
PINGGY_URL_RE = re.compile(
    r"https://(?!dashboard\.|docs\.|www\.)[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.pinggy\.(?:link|online)"
)
LHR_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.lhr\.life")


def _ensure_cloudflared(bin_path: str = "/tmp/cloudflared", label: str = "Tunnel") -> str | None:
    if os.path.isfile(bin_path) and os.access(bin_path, os.X_OK):
        return bin_path
    tmp_path = bin_path + ".tmp"
    try:
        print(f"  [{label}] Downloading cloudflared binary...", flush=True)
        urllib.request.urlretrieve(CLOUDFLARED_URL, tmp_path)
        os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, bin_path)
        return bin_path
    except Exception as exc:
        print(f"  [{label}] cloudflared download failed ({exc}); using fallback tunnels.", flush=True)
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        return None


def _default_provider_attempts(
    port: int, bin_path: str = "/tmp/cloudflared", label: str = "Tunnel"
) -> list[tuple[str, list[str], re.Pattern]]:
    attempts: list[tuple[str, list[str], re.Pattern]] = []
    cf_bin = _ensure_cloudflared(bin_path=bin_path, label=label)
    if cf_bin:
        cf_http2 = [
            cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}",
            "--protocol", "http2", "--no-autoupdate",
        ]
        cf_auto = [
            cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}",
            "--no-autoupdate",
        ]
        attempts.extend([
            ("cloudflared (http2)", cf_http2, CF_URL_RE),
            ("cloudflared (auto)", cf_auto, CF_URL_RE),
            ("cloudflared (http2 retry)", cf_http2, CF_URL_RE),
        ])

    ssh_bin = shutil.which("ssh")
    if ssh_bin:
        common_ssh = [
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=30",
            "-o", "ConnectTimeout=15",
            "-o", "ExitOnForwardFailure=yes",
        ]
        attempts.append((
            "pinggy.io (HTTPS :443)",
            [ssh_bin, "-p", "443", *common_ssh, f"-R0:127.0.0.1:{port}", "a.pinggy.io"],
            PINGGY_URL_RE,
        ))
        attempts.append((
            "localhost.run (HTTPS)",
            [ssh_bin, *common_ssh, "-R", f"80:127.0.0.1:{port}", "nokey@localhost.run"],
            LHR_URL_RE,
        ))
    return attempts


def _terminate_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
    except Exception:
        pass
    try:
        if proc.stdout is not None:
            proc.stdout.close()
    except Exception:
        pass


class TunnelSupervisor:
    """Keeps a public HTTPS tunnel alive across retries, fallback providers, and reconnects."""

    def __init__(
        self,
        port: int,
        on_url: Callable[[str, str], None],
        *,
        label: str = "Tunnel",
        connect_timeout_s: float = 25.0,
        attempt_pause_s: float = 1.5,
        cycle_backoff_s: float = 8.0,
        provider_builder: Callable[[int], list[tuple[str, list[str], re.Pattern]]] | None = None,
    ):
        self.port = int(port)
        self.on_url = on_url
        self.label = label
        self.connect_timeout_s = float(connect_timeout_s)
        self.attempt_pause_s = float(attempt_pause_s)
        self.cycle_backoff_s = float(cycle_backoff_s)
        self._provider_builder = provider_builder or (
            lambda p: _default_provider_attempts(p, label=self.label)
        )
        self._stop = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen | None = None
        self.public_url: str | None = None
        self.provider: str | None = None
        self._thread = threading.Thread(
            target=self._run, daemon=True, name=f"tunnel-{self.port}"
        )

    def start(self) -> "TunnelSupervisor":
        self._thread.start()
        return self

    def terminate(self) -> None:
        self._stop.set()
        with self._proc_lock:
            proc = self._active_proc
            self._active_proc = None
        _terminate_proc(proc)

    def _set_active_proc(self, proc: subprocess.Popen | None) -> None:
        with self._proc_lock:
            self._active_proc = proc

    def _run_attempt(self, provider: str, cmd: list[str], pattern: re.Pattern) -> bool:
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except Exception as exc:
            print(f"  [{self.label}] Failed to launch {provider}: {exc}", flush=True)
            return False

        self._set_active_proc(proc)
        wake = threading.Event()
        found_url: list[str] = []

        def _reader():
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    if self._stop.is_set():
                        break
                    if not found_url:
                        m = pattern.search(line)
                        if m:
                            found_url.append(m.group(0))
                            wake.set()
                            continue
                        low = line.lower()
                        if any(tok in low for tok in ("err", "failed", "error", "timeout", "timed out")):
                            print(f"  [{self.label}] ({provider}) {line.strip()}", flush=True)
            except Exception:
                pass
            finally:
                wake.set()

        reader_t = threading.Thread(target=_reader, daemon=True)
        reader_t.start()

        timed_out = False
        deadline = time.monotonic() + self.connect_timeout_s
        while not self._stop.is_set() and not wake.is_set():
            rem = deadline - time.monotonic()
            if rem <= 0:
                timed_out = not wake.is_set()
                break
            wake.wait(timeout=min(0.4, rem))

        if self._stop.is_set():
            _terminate_proc(proc)
            self._set_active_proc(None)
            return False

        if not found_url:
            if timed_out:
                print(
                    f"  [{self.label}] {provider} timed out after {int(self.connect_timeout_s)}s — trying next...",
                    flush=True,
                )
            else:
                print(
                    f"  [{self.label}] {provider} exited before establishing tunnel — trying next...",
                    flush=True,
                )
            _terminate_proc(proc)
            self._set_active_proc(None)
            return False

        url = found_url[0]
        self.public_url = url
        self.provider = provider
        try:
            self.on_url(url, provider)
        except Exception as exc:
            print(f"  [{self.label}] URL callback error: {exc}", flush=True)

        while not self._stop.is_set() and proc.poll() is None:
            self._stop.wait(timeout=0.5)

        if not self._stop.is_set():
            print(
                f"  [{self.label}] {provider} tunnel closed (code={proc.returncode}) — reconnecting...",
                flush=True,
            )
        _terminate_proc(proc)
        self._set_active_proc(None)
        return True

    def _run(self) -> None:
        cycle = 0
        while not self._stop.is_set():
            cycle += 1
            attempts = self._provider_builder(self.port)
            if not attempts:
                print(f"  [{self.label}] No tunnel providers available; retrying in {int(self.cycle_backoff_s)}s...", flush=True)
                self._stop.wait(timeout=self.cycle_backoff_s)
                continue

            had_connection = False
            for idx, (provider, cmd, pattern) in enumerate(attempts, start=1):
                if self._stop.is_set():
                    break
                print(f"  [{self.label}] Trying {provider} ({idx}/{len(attempts)})...", flush=True)
                if self._run_attempt(provider, cmd, pattern):
                    had_connection = True
                    break
                if not self._stop.is_set() and idx < len(attempts):
                    self._stop.wait(timeout=self.attempt_pause_s)

            if self._stop.is_set():
                break
            if not had_connection:
                print(
                    f"  [{self.label}] All tunnel providers timed out on attempt cycle #{cycle}; "
                    f"retrying in {int(self.cycle_backoff_s)}s...",
                    flush=True,
                )
                self._stop.wait(timeout=self.cycle_backoff_s)


def start_resilient_tunnel(
    port: int,
    on_url: Callable[[str, str], None],
    *,
    label: str = "Tunnel",
    connect_timeout_s: float = 25.0,
) -> TunnelSupervisor:
    """Starts a resilient background HTTPS tunnel supervisor for `port`."""
    sup = TunnelSupervisor(
        port=port,
        on_url=on_url,
        label=label,
        connect_timeout_s=connect_timeout_s,
    )
    return sup.start()
