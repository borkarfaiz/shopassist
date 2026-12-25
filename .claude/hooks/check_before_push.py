"""Hook: before Claude pushes or opens a pull request, run scripts/check.py. If it fails, the command doesn't run.

Commits are never checked, so unfinished work can always be saved. Claude Code sends the tool call as JSON on stdin;
exit code 2 blocks it and shows Claude what we print to stderr. This is a reminder, not a security barrier: a push
hidden inside a script isn't noticed, and neither is one from your own terminal.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_SECONDS = 540  # less than this hook's timeout in settings.json: a hook that times out doesn't block

# Text that only mentions a push, such as a commit message, must not count.
QUOTED = re.compile(
    r"""<<-?\s*(['"]?)(\w+)\1.*?^\s*\2\s*$   # bash heredoc
    | @'.*?^'@ | @".*?^"@                    # PowerShell here-string
    | '[^']*' | "(?:\\.|[^"\\])*"            # quoted text
    """,
    re.VERBOSE | re.DOTALL | re.MULTILINE,
)
SHARES_CODE = re.compile(
    r"""(?:^|[;&|(){}])\s*                   # where a command starts
    (?:\w+=\S*\s+)*                          # VAR=value before it
    (?: git(?:\.exe)?(?:\s+-[Cc]\s+\S+|\s+-\S+)*\s+push
      | gh(?:\.exe)?\s+pr\s+(?:create|new) )(?![\w-])
    """,
    re.VERBOSE | re.MULTILINE,
)


def shares_code(command: str) -> bool:
    return bool(SHARES_CODE.search(QUOTED.sub("QUOTED", command)))


def main() -> int:
    if not shares_code(json.load(sys.stdin)["tool_input"].get("command", "")):
        return 0

    # Output goes to a file: with a pipe, a test process that outlives the timeout would keep us waiting.
    with tempfile.TemporaryFile() as output:
        check = [sys.executable, str(ROOT / "scripts" / "check.py")]
        try:
            code = subprocess.run(
                check, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS
            ).returncode
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f"Blocked: the checks couldn't finish ({error}).", file=sys.stderr)
            return 2
        if code == 0:
            return 0
        output.seek(0)
        lines = output.read().decode("utf-8", errors="replace").splitlines()

    sys.stderr.reconfigure(encoding="utf-8")
    print("Blocked: scripts/check.py failed. Nothing was pushed, and no files changed.", file=sys.stderr)
    print("\n".join(lines[-60:]), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
