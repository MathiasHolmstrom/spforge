"""Run the normal full pre-push pytest gate through the admitted remote service."""

import json
import subprocess
import sys
from pathlib import Path


def main():
    config_path = Path.home() / ".codex/model-work-infrastructure.json"
    config = json.loads(config_path.read_text())
    command = config["dependency_checks"]["command"]
    if (
        not isinstance(command, list)
        or not command
        or not all(isinstance(part, str) for part in command)
    ):
        raise ValueError("admitted dependency check command required; no heavy local fallback")
    repository = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [
            *command,
            "--repository",
            str(repository),
            "--infrastructure",
            str(config_path),
            *sys.argv[1:],
        ],
        check=False,
        timeout=1200,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
