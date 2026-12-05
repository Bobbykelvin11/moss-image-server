#!/usr/bin/env python3
"""Start the Moss Studio server + a free Cloudflare quick tunnel and print URL + token.

Works the same on Kaggle, Colab, Vast.ai and RunPod:  python server/start.py
Optional env: MOSS_TOKEN (else random), MOSS_PORT (8000), MOSS_MODE (auto|full|offload|lowvram), HF_TOKEN.
"""
import os
import platform
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.environ.get("MOSS_PORT", "8000")
TOKEN = os.environ.get("MOSS_TOKEN") or secrets.token_urlsafe(18)
os.environ["MOSS_TOKEN"] = TOKEN
if os.path.isdir("/kaggle") and "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = "/tmp/hf"          # /kaggle/working is capped at 20 GB; the model is 27 GB
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def get_cloudflared():
    path = shutil.which("cloudflared")
    if path:
        return path
    arch = "arm64" if platform.machine() in ("aarch64", "arm64") else "amd64"
    dest = os.path.join(HERE, "cloudflared")
    if not os.path.exists(dest):
        url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"
        print("[moss] downloading cloudflared ...", flush=True)
        urllib.request.urlretrieve(url, dest)
        os.chmod(dest, os.stat(dest).st_mode | stat.S_IEXEC)
    return dest


def banner(url):
    line = "=" * 64
    print(f"\n{line}\n  MOSS STUDIO SERVER IS ONLINE\n{line}")
    print(f"  Server URL : {url}")
    print(f"  Token      : {TOKEN}")
    print(f"  One-tap code (paste into the app's URL box):\n  {url}|{TOKEN}")
    print(f"{line}\n  The model keeps loading for a few minutes after this.")
    print("  In the app press Test connection: it says 'Model ready' when done.")
    print("  STOP THIS CELL / INSTANCE WHEN FINISHED so you are not billed or timed out.")
    print(line + "\n", flush=True)


def main():
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", "0.0.0.0",
                               "--port", PORT, "--log-level", "warning"], cwd=HERE, env=os.environ)
    time.sleep(3)
    tunnel = subprocess.Popen([get_cloudflared(), "tunnel", "--no-autoupdate", "--url", f"http://localhost:{PORT}"],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    shown = False
    try:
        for line in tunnel.stdout:
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m and not shown:
                banner(m.group(0))
                shown = True
            elif "ERR" in line:
                print(line.strip(), flush=True)
            if server.poll() is not None:
                print("[moss] server stopped", flush=True)
                break
    except KeyboardInterrupt:
        pass
    finally:
        tunnel.terminate()
        server.terminate()


if __name__ == "__main__":
    main()
