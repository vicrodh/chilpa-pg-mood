"""JSON-RPC 2.0 line server for the Chilpa process runtime."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import threading

# Each track has its thread, and a "quiet" pass is one core. The linear algebra
# library would take every core of the computer for the smallest step, and
# reserve 840 MB of address space for it. It reads this when NumPy loads it.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from chilpa_mood.models import Refused
from chilpa_mood.service import CONCURRENCY, Service

# Every track may be in its analysis and status, settings and an abort are
# still answered.
WORKERS = CONCURRENCY + 4

service = Service()
output_lock = threading.Lock()


def answer(service, request):
    identity = request.get("id")
    try:
        if request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str):
            raise ValueError("Invalid JSON-RPC request.")
        result = service.dispatch(request["method"], request.get("params") or {})
        return {"jsonrpc": "2.0", "id": identity, "result": result}
    except Exception as error:
        said = {"code": -32603, "message": str(error) or type(error).__name__}
        if isinstance(error, Refused):
            said["data"] = {"reason": error.reason}
        return {"jsonrpc": "2.0", "id": identity, "error": said}


def respond(request):
    reply = answer(service, request)
    with output_lock:
        sys.stdout.write(json.dumps(reply, ensure_ascii=False, separators=(",", ":")) + "\n")
        sys.stdout.flush()


def main():
    # The channel is UTF-8 on every system. Windows gives a piped stream the
    # ANSI code page, and a reply in Spanish came out in cp1252, which the
    # host cannot read as JSON and dropped: the call then timed out.
    sys.stdin.reconfigure(encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    with ThreadPoolExecutor(max_workers=WORKERS) as workers:
        for line in sys.stdin:
            if len(line) > 3 * 1024 * 1024:
                continue
            try:
                request = json.loads(line)
                if isinstance(request, dict) and request.get("id") is not None:
                    workers.submit(respond, request)
            except ValueError:
                continue


if __name__ == "__main__":
    main()
