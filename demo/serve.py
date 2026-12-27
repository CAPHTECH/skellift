#!/usr/bin/env python3
"""Local dev server with COOP/COEP headers, allow-listed paths, and optional --lan / --https."""

from __future__ import annotations

import argparse
import http.server
import os
import socket
import ssl
import subprocess
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
ALLOWED_PREFIXES = ("bench/", "demo/", "sdk/", "crate/pkg/", "engine/pkg/")
CERT_DIR = Path.home() / ".cache" / "skellift-dev-tls"
CERT_PATH = CERT_DIR / "dev_cert.pem"
KEY_PATH = CERT_DIR / "dev_key.pem"
CERT_IP_PATH = CERT_DIR / "dev_ip.txt"


class Handler(http.server.SimpleHTTPRequestHandler):
    def _is_allowed_request_path(self) -> bool:
        raw_path = unquote(urlsplit(self.path).path)
        if raw_path in ("/", "/index.html"):
            return True
        norm = os.path.normpath(raw_path).lstrip("/")
        if norm.startswith("..") or any(part.startswith(".") for part in Path(norm).parts):
            return False
        if not any(norm.startswith(p) or norm == p.rstrip("/") for p in ALLOWED_PREFIXES):
            return False
        fs_path = (REPO_ROOT / norm).resolve()
        try:
            fs_path.relative_to(REPO_ROOT)
        except ValueError:
            return False
        return True

    def do_GET(self) -> None:
        if not self._is_allowed_request_path():
            self.send_error(403, "Forbidden")
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        if not self._is_allowed_request_path():
            self.send_error(403, "Forbidden")
            return
        super().do_HEAD()

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


def detect_lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def _cert_needs_regen(lan_ip: str) -> bool:
    if not (CERT_PATH.exists() and KEY_PATH.exists() and CERT_IP_PATH.exists()):
        return True
    if CERT_IP_PATH.read_text(encoding="utf-8").strip() != lan_ip:
        return True
    # Regenerate if older than 5 days (cert validity is 7 days)
    if time.time() - CERT_PATH.stat().st_mtime > 5 * 86400:
        return True
    return False


def ensure_self_signed_cert(lan_ip: str) -> None:
    if not _cert_needs_regen(lan_ip):
        return
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(CERT_DIR, 0o700)
    san = f"DNS:localhost,IP:127.0.0.1,IP:{lan_ip}"
    cmd = [
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
        "-keyout", str(KEY_PATH),
        "-out", str(CERT_PATH),
        "-days", "7",
        "-subj", "/CN=skellift-local",
        "-addext", f"subjectAltName={san}",
    ]
    subprocess.run(cmd, check=True)
    os.chmod(KEY_PATH, 0o600)
    CERT_IP_PATH.write_text(lan_ip, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SkelLift local HTTP/HTTPS dev server")
    p.add_argument("--host", type=str, default=None, help="Bind host (default 127.0.0.1, or 0.0.0.0 with --lan)")
    p.add_argument("--port", type=int, default=8080, help="Bind port (default 8080)")
    p.add_argument("--lan", action="store_true", help="Bind 0.0.0.0 and print LAN URLs for iPhone/iPad/PC testing")
    p.add_argument("--https", action="store_true", help="Enable self-signed HTTPS (required for mobile camera/WebGPU)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(REPO_ROOT)
    host = args.host if args.host is not None else ("0.0.0.0" if args.lan else "127.0.0.1")
    lan_ip = detect_lan_ip()
    scheme = "https" if args.https else "http"

    httpd = ReusableThreadingHTTPServer((host, args.port), Handler)
    if args.https:
        ensure_self_signed_cert(lan_ip)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(CERT_PATH), keyfile=str(KEY_PATH))
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)

    display_host = lan_ip if (args.lan or host == "0.0.0.0") else host
    base = f"{scheme}://{display_host}:{args.port}/demo"
    print(f"Serving at {base}/ (allow-listed paths only)")
    print(f"  Landing Page:   {base}/index.html")
    print(f"  NEON SLASH:     {base}/neon_slash.html")
    print(f"  AURA FLOW:      {base}/aura_flow.html")
    print(f"  REP STUDIO:     {base}/rep_studio.html")
    print(f"  PRIVACY AVATAR: {base}/privacy_avatar.html")
    print(f"  SDK Demo:       {base}/sdk_demo.html")
    print(f"  Device Bench:   {base}/bench.html")
    print(f"  SkelLift Studio: {base}/studio.html")
    if args.https:
        print("  (Self-signed TLS: accept the one-time browser warning on iPhone/iPad/PC)")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
