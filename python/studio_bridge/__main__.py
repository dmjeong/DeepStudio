"""Run the desktop engine connection on redirected standard streams."""

import argparse
from contextlib import suppress
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=Path(
        os.environ.get("DEEP_STUDIO_DESKTOP_STATE_DIR") or
        Path.home() / ".deep-vision-studio-desktop"))
    args = parser.parse_args()
    if not args.state_dir.is_absolute():
        parser.error("--state-dir must be an absolute path")

    # Keep a private handle for frames. Even native libraries writing directly
    # to fd 1 will use stderr after this redirect.
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        from .bridge import StudioBridge
        bridge = StudioBridge(args.state_dir)
        try:
            return bridge.serve(sys.stdin.buffer, reply)
        finally:
            with suppress(BrokenPipeError):
                bridge.close()


if __name__ == "__main__":
    raise SystemExit(main())
