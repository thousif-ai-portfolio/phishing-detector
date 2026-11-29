"""Take screenshots of the running web app for the report and slides.

Starts the Flask app, opens it in headless Microsoft Edge (a throw-away profile,
not your normal browser profile) and saves PNGs into results/.
The example inputs are typed text only - no link is ever opened.

    python scripts\\take_screenshots.py
"""
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PORT = 5057
EDGE = next((p for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                         r"C:\Program Files\Microsoft\Edge\Application\msedge.exe") if Path(p).exists()), None)

EXAMPLE_PHISH_URL = "http://secure-paypa1-account-verify.com-login.xyz/signin"
EXAMPLE_SAFE_URL = "https://www.wikipedia.org"
EXAMPLE_EMAIL = """Subject: Urgent: your account has been suspended

Dear customer,

We detected unusual activity on your account and it has been temporarily suspended.
To avoid permanent closure you must verify your identity within 24 hours.

Click here to confirm your account: http://secure-paypa1-account-verify.com-login.xyz/signin

If you do not verify immediately, your access will be locked.

Security Team
"""


def wait_for_server(timeout=180):
    url = f"http://127.0.0.1:{PORT}/api/health"
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001 - server still starting / models loading
            pass
        time.sleep(2)
    return False


def shot(hash_part: str, out: Path, height=1400, budget_ms=60000):
    with tempfile.TemporaryDirectory() as profile:
        url = f"http://127.0.0.1:{PORT}/{hash_part}"
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={profile}",
                        "--no-first-run", f"--window-size=1280,{height}", f"--virtual-time-budget={budget_ms}",
                        f"--screenshot={out}", url], check=False, timeout=240,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("saved" if out.exists() else "FAILED", out.name)


def main():
    if not EDGE:
        sys.exit("Microsoft Edge not found; take screenshots manually (Win + Shift + S).")
    RES.mkdir(exist_ok=True)
    env = {"PORT": str(PORT), "PHISH_RATE_LIMIT": "1000"}
    import os
    server = subprocess.Popen([sys.executable, str(ROOT / "app" / "app.py")], cwd=ROOT,
                              env={**os.environ, **env}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_for_server():
            sys.exit("Server did not become ready (are the models in models/?)")
        q = urllib.parse.quote
        shot("", RES / "screenshot_home.png", height=900, budget_ms=5000)
        shot(f"#url={q(EXAMPLE_PHISH_URL, safe='')}", RES / "screenshot_url_phishing.png", 960, 20000)
        shot(f"#url={q(EXAMPLE_SAFE_URL, safe='')}", RES / "screenshot_url_safe.png", 820, 20000)
        if "--url-only" not in sys.argv:
            shot(f"#email={q(EXAMPLE_EMAIL, safe='')}", RES / "screenshot_email.png", 1190, 180000)
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
