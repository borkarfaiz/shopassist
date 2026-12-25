"""Is this ready to share? Lint, formatting, then all the tests. Stops at the first one that fails.

Run: uv run python scripts/check.py     (about 90 seconds, needs Postgres)
Also run by /check in Claude Code, and by the hook in .claude/hooks/check_before_push.py.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = {
    "Lint": ["ruff", "check", "."],
    "Formatting": ["ruff", "format", "--check", "src", "tests", "scripts", ".claude/hooks"],
    "Tests": ["pytest", "-q"],
}


def main() -> int:
    for name, command in STEPS.items():
        print(f"== {name}", flush=True)
        if subprocess.run([sys.executable, "-m", *command], cwd=ROOT).returncode != 0:
            print(f"== {name} failed", flush=True)
            return 1
    print("== All checks passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
