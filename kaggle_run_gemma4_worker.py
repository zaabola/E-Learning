"""
Dedicated GPU Worker for Model #9: Gemma 4 E4B Oral Explanation Verifier
(`kaggle_run_gemma4_worker.py`)
======================================================================
Runs `google/gemma-4-E4B-it` on a dedicated Google Colab / Kaggle GPU worker:
  - `--precision auto` (default): single-GPU 4-bit NF4 with FP16 compute on
    Tesla T4 / pre-Ampere GPUs (auto-installing `bitsandbytes` if missing) for
    fast Tensor Core speed (~6 GB VRAM, zero CPU offload), or native `bfloat16`
    on Ampere+ GPUs with >= 19 GiB free VRAM.
  - Keeps Notebook 1's ~57 GB disk and 30 GiB VRAM free for Models #1-#8.

Usage on Kaggle / Colab Notebook 2:
  !python kaggle_run_gemma4_worker.py

Then copy the printed HTTPS tunnel URL into Notebook 1 (`--verifier-url` or
paste it directly into the Oral Verifier UI bar).
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(REPO_ROOT, "Models")
for _p in (REPO_ROOT, MODELS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Models.OralVerifier.gemma4_verifier_service import OralExplanationVerifierService
from kaggle_tunnel import start_resilient_tunnel


def _start_cloudflare_tunnel(port: int = 8001):
    """Starts a resilient HTTPS tunnel (Cloudflare with SSH fallback) for Notebook 2."""

    def _print_banner(public_url: str, provider: str) -> None:
        print("\n" + "=" * 88)
        print(f"  NOTEBOOK 2 GEMMA 4 E4B WORKER READY ({provider}):")
        print(f"  >>>  {public_url}  <<<")
        print("=" * 88)
        print("  How to connect Notebook 1 (Main RPG Server) to this Gemma 4 worker:")
        print("    - Option A (Boot flag):   !python kaggle_run_game.py --verifier-url " + public_url)
        print("    - Option B (Live in UI):  Open Bedroom/Ada PC -> [2] ORAL VERIFIER,")
        print("                              paste the URL above into GEMMA 4 WORKER (NB2),")
        print("                              and click CONNECT!")
        print("=" * 88 + "\n", flush=True)

    return start_resilient_tunnel(port=port, on_url=_print_banner, label="NB2 Tunnel")


class Gemma4WorkerHTTPHandler(BaseHTTPRequestHandler):
    """Minimal CORS-enabled async JSON worker exposing Gemma 4 verification routes."""

    verifier_service: OralExplanationVerifierService = None
    MAX_BODY_BYTES = 60 * 1024 * 1024

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > self.MAX_BODY_BYTES:
            raise ValueError("Payload exceeds 60 MB limit.")
        if length <= 0:
            return {}
        chunks = []
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        route = parsed.path
        svc = self.verifier_service
        if svc is None:
            self._send_json({"error": "OralExplanationVerifierService uninitialized"}, status=503)
            return

        if route in ("/health", "/api/oral_verifier/status"):
            self._send_json(svc.get_status())
            return

        if route == "/api/oral_verifier/job":
            qs = parse_qs(parsed.query)
            job_id = (qs.get("job_id") or [""])[0]
            job = svc.get_job(job_id)
            if not job:
                self._send_json({"error": f"Unknown verifier job_id: {job_id}"}, status=404)
                return
            self._send_json(job)
            return

        self._send_json({"error": f"Unknown NB2 worker route: {route}"}, status=404)

    def do_POST(self):
        route = urlparse(self.path).path
        svc = self.verifier_service
        if svc is None:
            self._send_json({"error": "OralExplanationVerifierService uninitialized"}, status=503)
            return

        if route != "/api/oral_verifier/verify":
            self._send_json({"error": f"Unknown NB2 worker route: {route}"}, status=404)
            return

        try:
            body = self._read_json_body()
        except Exception as exc:
            status_code = 413 if "60 MB limit" in str(exc) else 400
            self._send_json({"error": f"Invalid JSON body: {exc}"}, status=status_code)
            return

        job = svc.start_verify_job(
            pdf_b64=body.get("pdf_b64") or None,
            pdf_sha256=body.get("pdf_sha256") or None,
            pdf_name=str(body.get("pdf_name") or "course.pdf"),
            page_selection=body.get("page_selection") or None,
            page_numbers_override=body.get("page_numbers_override") or None,
            total_pages_override=body.get("total_pages_override") or None,
            audio_b64=body.get("audio_b64") or None,
            audio_filename=str(body.get("audio_filename") or "recording.wav"),
            pcm16_b64=body.get("pcm16_b64") or None,
            sample_rate=int(body.get("sample_rate") or 16000),
            transcript_hint=str(body.get("transcript_hint") or ""),
            language=str(body.get("language") or "fr"),
            course_title=str(body.get("course_title") or ""),
            save_artifacts=False,
        )
        print(
            f"  [NB2 GEMMA 4] Started job={job['job_id']} | pages={body.get('page_selection') or 'full-course-auto'} "
            f"| pdf_cached={bool(body.get('pdf_sha256') and not body.get('pdf_b64'))} | lang={body.get('language') or 'fr'}",
            flush=True,
        )
        self._send_json(job, status=202)


def main():
    parser = argparse.ArgumentParser(description="Dedicated Notebook 2 Gemma 4 E4B Worker")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8001, help="HTTP port (default: 8001)")
    parser.add_argument(
        "--precision",
        choices=["auto", "4bit", "bf16"],
        default="auto",
        help="Model precision: auto (fast single-GPU 4-bit NF4 with bitsandbytes on T4/pre-Ampere, native bfloat16 on Ampere+ >=19 GiB), 4bit, or bf16",
    )
    parser.add_argument("--no-preload", action="store_true", help="Lazy-load Gemma 4 on first request instead of at boot")
    parser.add_argument("--no-tunnel", action="store_true", help="Do not start cloudflared HTTPS tunnel")
    args = parser.parse_args()

    print("=" * 88)
    print("  BOOTING NOTEBOOK 2: DEDICATED GEMMA 4 E4B ORAL VERIFIER WORKER")
    print("=" * 88)

    gpu_desc = "CPU only"
    try:
        import torch

        if torch.cuda.is_available():
            gpu_desc = ", ".join(
                f"cuda:{i} {torch.cuda.get_device_properties(i).name}"
                for i in range(torch.cuda.device_count())
            )
    except Exception:
        pass

    service = OralExplanationVerifierService(keep_model_loaded=True, precision_mode=args.precision)
    ov = service.get_status()
    print(f"  [Worker] Model ID     : {ov.get('model_id')}")
    print(f"  [Worker] Transformers : {ov.get('transformers_version')} | Gemma4={ov.get('gemma4_supported')}")
    print(f"  [Worker] GPU(s)       : {gpu_desc}")
    print(f"  [Worker] CUDA Free    : {ov.get('total_free_vram_gib')} GiB | Precision={args.precision} | PyMuPDF={ov.get('pymupdf_available')}")

    if not args.no_preload:
        print(f"  [Worker] Pre-loading google/gemma-4-E4B-it (precision={args.precision})...", flush=True)
        info = service.preload_gemma4()
        offloaded = int(info.get("offloaded_modules", 0) or 0)
        print(
            f"  [Worker] Ready: {info.get('precision')} on {info.get('devices')} "
            f"(offloaded={offloaded})",
            flush=True,
        )
        if offloaded > 0:
            print(
                f"  [Worker] WARNING: {offloaded} module(s) offloaded to CPU/disk! "
                "Inference will be VERY slow — ensure bitsandbytes is installed for 4-bit NF4 on T4.",
                flush=True,
            )

    Gemma4WorkerHTTPHandler.verifier_service = service
    httpd = ThreadingHTTPServer((args.host, args.port), Gemma4WorkerHTTPHandler)
    print(f"  [Worker] Listening on http://{args.host}:{args.port}", flush=True)

    tunnel_proc = None if args.no_tunnel else _start_cloudflare_tunnel(port=args.port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Notebook 2 Gemma 4 Worker...")
        httpd.server_close()
        if tunnel_proc:
            tunnel_proc.terminate()


if __name__ == "__main__":
    main()
