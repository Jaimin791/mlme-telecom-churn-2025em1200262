"""Start one local server, run HTTP profiling and stop it reliably.
Jaimin Ashokkumar Purohit, 2025EM1200262.
"""

from pathlib import Path
import subprocess, sys, time, socket, json
import httpx
from src.config import ROOT
from serving.benchmark import run


def profile():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    # The short release/rebind interval is suitable for this local reproducibility helper.
    log = ROOT / "reports/local_server.log"
    with log.open("w") as handle:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "serving.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
            ],
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(200):
                if process.poll() is not None:
                    raise RuntimeError(
                        "Server exited; inspect reports/local_server.log"
                    )
                try:
                    with httpx.Client(timeout=0.5, trust_env=False) as client:
                        if (
                            client.get(f"http://127.0.0.1:{port}/health").status_code
                            == 200
                        ):
                            break
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("Server did not become ready")
            return run(f"http://127.0.0.1:{port}")
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    profile()
