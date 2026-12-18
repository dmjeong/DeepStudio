"""Run the actual Visual Studio build without wpf.py's interpreter overrides."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", action="store_true")
    args = parser.parse_args()
    desktop = Path(__file__).resolve().parents[1]
    app = desktop / "src/DeepStudio.App/bin/Release/net11.0-windows/DeepStudio.App.exe"
    expected = desktop / "artifacts/python-env/Scripts/python.exe" if args.prepared else Path(sys.executable)
    env = os.environ.copy()
    for key in ("DEEPSTUDIO_ROOT", "DEEPSTUDIO_PYTHON", "PYTHONHOME", "PYTHONPATH",
                "CONDA_PREFIX", "VIRTUAL_ENV"):
        env.pop(key, None)
    with TemporaryDirectory(prefix="wpf 실행 ") as folder:
        log = Path(folder) / "smoke.log"
        env.update(DEEPSTUDIO_SMOKE_LOG=str(log), DEEPSTUDIO_STATE_DIR=folder)
        result = subprocess.run([str(app), "--smoke-test"], cwd=folder, env=env, timeout=90)
        text = log.read_text(encoding="utf-8-sig") if log.exists() else ""
        print(text)
        if result.returncode or "WPF engine connected" not in text:
            raise RuntimeError(f"Direct source launch failed ({result.returncode})")
        actual = Path(text.splitlines()[0].removeprefix("Python executable: "))
        if not actual.samefile(expected):
            raise RuntimeError(f"Selected {actual}, expected {expected}")


if __name__ == "__main__":
    main()
