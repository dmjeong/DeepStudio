"""Isolated native model worker. The parent stages only signed source files."""
import json
from pathlib import Path
import sys


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model_runtime.container_entrypoint import _load_handlers
    from model_runtime.worker_protocol import request_frame
    from model_runtime.worker_server import WorkerServer

    base = Path.cwd()
    commands, request = json.loads((base / "request.json").read_bytes())
    manifest = base / "code" / "manifest.json"
    model_id = json.loads(manifest.read_bytes())["model_id"]
    server = WorkerServer(_load_handlers(manifest))
    payload = json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8")
    results = {}
    if "prepare" in server.handlers:
        commands.insert(0, "prepare")
    for name in commands:
        response = server.dispatch(request_frame(name, name, model_id=model_id, encoding="json", payload=payload))
        if response.header.get("type") != "response" or response.header.get("status") != "ok":
            raise RuntimeError(f"{name} · {response.header.get('message', 'invalid result')}")
        result = json.loads(response.payload) if response.payload else dict(response.header)
        if not isinstance(result, dict):
            raise ValueError("Windows pack response must be a JSON object")
        results[name] = {key: value for key, value in result.items()
                         if key not in {"request_id", "command", "type", "status"}}
        if not results[name] and name != "prepare":
            raise ValueError(f"{name} · empty response")
    (base / "result.json").write_text(json.dumps(results, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
