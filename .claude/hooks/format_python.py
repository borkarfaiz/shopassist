"""Hook: after Claude edits a Python file, fix and format that file with ruff.

Claude Code sends the tool call as JSON on stdin. Exit code 2 shows Claude what we print to stderr.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def ruff(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "ruff", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8"
    )


def main() -> int:
    path = Path(json.load(sys.stdin)["tool_input"]["file_path"]).resolve()
    if path.suffix != ".py" or not path.is_relative_to(ROOT) or not path.exists():
        return 0

    # Unused imports (F401) are reported, not removed: an import is often added one edit before the code that uses it.
    lint = ruff("check", "--fix", "--unfixable", "F401", str(path))
    formatting = ruff("format", str(path))
    if lint.returncode or formatting.returncode:
        print(f"ruff found problems it can't fix:\n{lint.stdout}{lint.stderr}{formatting.stderr}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
