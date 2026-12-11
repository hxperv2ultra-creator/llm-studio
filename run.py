"""Start Local LLM Studio: python run.py [--port 8000] [--host 127.0.0.1] [--no-browser]"""
import argparse
import os
import socket
import sys
import threading
import webbrowser


def free_port(host: str, start: int) -> int:
    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return start


def main():
    if sys.version_info < (3, 9):
        sys.exit("Python 3.9 or newer is required (3.11 or 3.12 recommended).")
    ap = argparse.ArgumentParser(description="Local LLM Studio")
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only this computer (safe default)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--wait-port", action="store_true", help="wait for the port to be free (used when restarting after an update)")
    args = ap.parse_args()

    try:
        import uvicorn
    except ImportError:
        sys.exit("Dependencies are missing. Run the start script (start.sh / start.bat) instead of run.py.")

    if args.wait_port:  # restarting after an update: wait until the old copy has released the port
        import time
        for _ in range(40):
            if free_port(args.host, args.port) == args.port:
                break
            time.sleep(0.5)
    port = free_port(args.host, args.port)
    os.environ["LLM_APP_PORT"] = str(port)
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{port}"
    print(f"\n  Local LLM Studio is running at {url}\n  Press Ctrl+C to stop.\n", flush=True)
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run("app.main:app", host=args.host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
