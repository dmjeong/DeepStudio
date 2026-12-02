"""Install the tracking UI into the Python that runs this file."""
import os
from importlib import metadata
from pathlib import Path
import subprocess
import sys
import tempfile


def repair():
    requirements = Path(__file__).with_name("requirements-mlflow.txt")
    # pip may otherwise replace already-loaded numeric or web runtime packages.
    with tempfile.TemporaryDirectory(prefix="studio-mlflow-pip-") as tmp:
        constraints = Path(tmp) / "installed.txt"
        keep = []
        for name in ("torch", "torchvision", "numpy", "fastapi", "uvicorn"):
            try:
                keep.append(f"{name}=={metadata.version(name)}")
            except metadata.PackageNotFoundError:
                continue
        constraints.write_text("\n".join(keep), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", "install",
                        "--no-input", "-r", str(requirements), "-c", str(constraints)], check=True)
    # Test both tracking and the full server in a fresh interpreter.
    subprocess.run([sys.executable, "-c", "from mlflow.tracking.client import MlflowClient; "
                    "from mlflow.server.fastapi_app import app; from sqlalchemy import create_engine"],
                   env={**os.environ, "MLFLOW_DISABLE_TELEMETRY": "true", "MLFLOW_DISABLE_AGENT_HINT": "true"},
                   check=True)


if __name__ == "__main__":
    print("Python:", sys.executable, flush=True)
    repair()
    print("MLflow is ready.", flush=True)
