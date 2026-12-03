"""
Resilient HTTPS tunnel supervisor for Kaggle / Colab servers (`kaggle_tunnel.py`).

Handles Cloudflare quick-tunnel timeouts AND HTTP 429 rate limits cleanly:
  - Fast-skips remaining `cloudflared` retries in the cycle upon HTTP 429 / Tunnelstore error
  - Falls back to zero-signup HTTPS tunnels:
      * Optional `ngrok` via `pyngrok` (if `NGROK_AUTHTOKEN` env var + `pyngrok` are present)
      * Optional native `pinggy` Python SDK (if installed)
      * Non-interactive SSH (`-T`, ANSI-stripped, POSIX `start_new_session=True`):
        - `localhost.run` (CloudEvent JSON `-- --output json` + `*.lhr.life` / `*.lhrtunnel.link`)
        - `pinggy.io` (`free@a.pinggy.io` over port 443 -> `*.free.pinggy.net` / `*.run.pinggy-free.link`)
  - Logs diagnostic tail lines whenever an attempt fails so errors are never silent
  - Auto-reconnects if an active tunnel drops mid-session
"""

from __future__ import annotations

from collections import deque
import importlib.util
import json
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

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

CF_URL_RE = re.compile(
    r"https://(?!api\.)[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)+\.trycloudflare\.com"
)
LHR_URL_RE = re.compile(
    r"(?:https://)?(?<![a-zA-Z0-9.-])(?!admin\.|www\.)[a-zA-Z0-9-]+\.(?:lhr\.life|lhrtunnel\.link|lhr\.rocks)"
)
PINGGY_URL_RE = re.compile(
    r"https://(?!dashboard\.|docs\.|www\.)[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.pinggy(?:-[a-zA-Z0-9]+)?\.(?:link|online|net)"
)


def _strip_ansi(line: str) -> str:
    return ANSI_RE.sub("", line or "")


def _normalize_url(raw: str) -> str:
    u = raw.strip()
    return u if u.startswith("https://") else f"https://{u}"


def _extract_matching_url(line: str, pattern: re.Pattern) -> str | None:
    clean = _strip_ansi(line).strip()
    if clean.startswith("{"):
        try:
            obj = json.loads(clean)
            if isinstance(obj, dict):
                data = obj.get("data") if isinstance(obj.get("data"), dict) else {}
                addr = str(obj.get("address") or data.get("address") or "").strip()
                host = re.sub(r"^https?://", "", addr, flags=re.I).split("/", 1)[0]
                if (
                    host
                    and "." in host
                    and " " not in host
                    and host.lower() != "localhost.run"
                    and not host.lower().startswith(("admin.", "www.", "api."))
                ):
                    return _normalize_url(addr if addr.startswith("https://") else host)
        except Exception:
            pass
    m = pattern.search(clean)
    return _normalize_url(m.group(0)) if m else None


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


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _default_provider_attempts(
    port: int, bin_path: str = "/tmp/cloudflared", label: str = "Tunnel"
) -> list[tuple[str, list[str] | str, re.Pattern | None]]:
    attempts: list[tuple[str, list[str] | str, re.Pattern | None]] = []

    if os.environ.get("NGROK_AUTHTOKEN", "").strip() and _has_module("pyngrok"):
        attempts.append(("ngrok", "__SDK_NGROK__", None))

    cf_bin = _ensure_cloudflared(bin_path=bin_path, label=label)
    if cf_bin:
        attempts.append((
            "cloudflared (http2)",
            [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--protocol", "http2", "--no-autoupdate"],
            CF_URL_RE,
        ))
        attempts.append((
            "cloudflared (auto)",
            [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
            CF_URL_RE,
        ))

    if _has_module("pinggy"):
        attempts.append(("pinggy SDK", "__SDK_PINGGY__", None))

    ssh_bin = shutil.which("ssh")
    if ssh_bin:
        base_ssh = [
            ssh_bin, "-T",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "IdentitiesOnly=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ConnectTimeout=15",
            "-o", "ExitOnForwardFailure=yes",
        ]
        attempts.append((
            "localhost.run (HTTPS)",
            [*base_ssh, "-o", "BatchMode=yes", "-R", f"80:127.0.0.1:{port}", "nokey@localhost.run", "--", "--output", "json"],
            LHR_URL_RE,
        ))
        attempts.append((
            "pinggy.io (HTTPS :443)",
            [*base_ssh, "-p", "443", "-o", "PubkeyAuthentication=no", f"-R0:127.0.0.1:{port}", "free@a.pinggy.io"],
            PINGGY_URL_RE,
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
        provider_builder: Callable[[int], list[tuple[str, list[str] | str, re.Pattern | None]]] | None = None,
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

    def _emit_url(self, url: str, provider: str) -> None:
        self.public_url = url
        self.provider = provider
        try:
            self.on_url(url, provider)
        except Exception as exc:
            print(f"  [{self.label}] URL callback error: {exc}", flush=True)

    def _run_ngrok_sdk(self) -> tuple[bool, bool]:
        try:
            from pyngrok import ngrok

            tok = os.environ.get("NGROK_AUTHTOKEN", "").strip()
            if tok:
                ngrok.set_auth_token(tok)
            tun = ngrok.connect(self.port, "http")
            url = str(getattr(tun, "public_url", tun) or "").replace("http://", "https://", 1)
            if not url.startswith("https://"):
                return False, False
            self._emit_url(url, "ngrok")
            while not self._stop.wait(timeout=0.5):
                pass
            try:
                ngrok.disconnect(tun.public_url)
            except Exception:
                pass
            return True, False
        except Exception as exc:
            print(f"  [{self.label}] ngrok SDK failed: {exc}", flush=True)
            return False, False

    def _run_pinggy_sdk(self) -> tuple[bool, bool]:
        tun = None
        try:
            import pinggy

            tun = pinggy.start_tunnel(forwardto=f"127.0.0.1:{self.port}")
            urls = [str(u) for u in (getattr(tun, "urls", None) or [])]
            https_urls = [u for u in urls if u.startswith("https://")]
            if not https_urls:
                print(f"  [{self.label}] pinggy SDK returned no HTTPS URLs ({urls})", flush=True)
                return False, False
            self._emit_url(https_urls[0], "pinggy SDK")
            while not self._stop.wait(timeout=0.5):
                pass
            return True, False
        except Exception as exc:
            print(f"  [{self.label}] pinggy SDK failed: {exc}", flush=True)
            return False, False
        finally:
            if tun is not None and hasattr(tun, "stop"):
                try:
                    tun.stop()
                except Exception:
                    pass

    def _run_attempt(
        self, provider: str, cmd: list[str] | str, pattern: re.Pattern | None
    ) -> tuple[bool, bool]:
        if cmd == "__SDK_NGROK__":
            return self._run_ngrok_sdk()
        if cmd == "__SDK_PINGGY__":
            return self._run_pinggy_sdk()
        assert isinstance(cmd, list) and pattern is not None

        env = dict(os.environ)
        env["SSH_ASKPASS_REQUIRE"] = "never"
        env["GIT_TERMINAL_PROMPT"] = "0"
        popen_kwargs = dict(
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except Exception as exc:
            print(f"  [{self.label}] Failed to launch {provider}: {exc}", flush=True)
            return False, False

        self._set_active_proc(proc)
        wake = threading.Event()
        found_url: list[str] = []
        recent_lines: deque[str] = deque(maxlen=6)
        rate_limited = [False]

        def _reader():
            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    if self._stop.is_set():
                        break
                    clean = _strip_ansi(raw_line).strip()
                    if not found_url:
                        if clean:
                            recent_lines.append(clean)
                        low = clean.lower()
                        if "429" in low or "tunnelstore" in low:
                            rate_limited[0] = True
                        url = _extract_matching_url(clean, pattern)
                        if url:
                            found_url.append(url)
                            wake.set()
                            continue
            except Exception:
                pass
            finally:
                wake.set()

        threading.Thread(target=_reader, daemon=True).start()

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
            return False, False

        if not found_url:
            for tail in list(recent_lines)[-3:]:
                print(f"  [{self.label}] ({provider}) {tail[:200]}", flush=True)
            reason = (
                f"timed out after {int(self.connect_timeout_s)}s"
                if timed_out
                else "exited before establishing tunnel"
            )
            print(f"  [{self.label}] {provider} {reason} — trying next...", flush=True)
            _terminate_proc(proc)
            self._set_active_proc(None)
            return False, rate_limited[0]

        self._emit_url(found_url[0], provider)

        while not self._stop.is_set() and proc.poll() is None:
            self._stop.wait(timeout=0.5)

        if not self._stop.is_set():
            print(
                f"  [{self.label}] {provider} tunnel closed (code={proc.returncode}) — reconnecting...",
                flush=True,
            )
        _terminate_proc(proc)
        self._set_active_proc(None)
        return True, False

    def _run(self) -> None:
        cycle = 0
        while not self._stop.is_set():
            cycle += 1
            attempts = self._provider_builder(self.port)
            if not attempts:
                print(
                    f"  [{self.label}] No tunnel providers available; retrying in {int(self.cycle_backoff_s)}s...",
                    flush=True,
                )
                self._stop.wait(timeout=self.cycle_backoff_s)
                continue

            had_connection = False
            cf_rate_limited = False
            for idx, (provider, cmd, pattern) in enumerate(attempts, start=1):
                if self._stop.is_set():
                    break
                if cf_rate_limited and "cloudflared" in provider.lower():
                    continue
                print(f"  [{self.label}] Trying {provider} ({idx}/{len(attempts)})...", flush=True)
                ok, was_rl = self._run_attempt(provider, cmd, pattern)
                if was_rl and "cloudflared" in provider.lower():
                    cf_rate_limited = True
                    print(
                        f"  [{self.label}] Cloudflare 429 rate-limit detected — skipping remaining cloudflared retries this cycle.",
                        flush=True,
                    )
                if ok:
                    had_connection = True
                    break
                if not self._stop.is_set() and idx < len(attempts):
                    self._stop.wait(timeout=self.attempt_pause_s)

            if self._stop.is_set():
                break
            if not had_connection:
                print(
                    f"  [{self.label}] All tunnel providers failed on cycle #{cycle}; "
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
