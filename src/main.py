"""JSON-RPC 2.0 line server for the Chilpa process runtime."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import threading

from chilpa_mood.service import Service


service = Service()
output_lock = threading.Lock()


def respond(request):
    identity = request.get("id")
    try:
        if request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str):
            raise ValueError("Invalid JSON-RPC request.")
        answer = service.dispatch(request["method"], request.get("params") or {})
        reply = {"jsonrpc": "2.0", "id": identity, "result": answer}
    except Exception as error:
        reply = {"jsonrpc": "2.0", "id": identity, "error": {"code": -32603, "message": str(error)}}
    with output_lock:
        sys.stdout.write(json.dumps(reply, ensure_ascii=False, separators=(",", ":")) + "\n")
        sys.stdout.flush()


def main():
    # The channel is UTF-8 on every system. Windows gives a piped stream the
    # ANSI code page, and a reply in Spanish came out in cp1252, which the
    # host cannot read as JSON and dropped: the call then timed out.
    sys.stdin.reconfigure(encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    with ThreadPoolExecutor(max_workers=2) as workers:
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
