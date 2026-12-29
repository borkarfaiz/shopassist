"""The Claude Code hooks in .claude/hooks: which commands need the checks first, and what happens to an edited file."""

import importlib.util
import io
import json
import subprocess
from pathlib import Path

import pytest

HOOKS = Path(__file__).parent.parent / ".claude" / "hooks"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HOOKS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


push_hook = load("check_before_push")
format_hook = load("format_python")


def send(monkeypatch, **tool_input) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"tool_input": tool_input})))


@pytest.mark.parametrize(
    "command",
    [
        "git push",
        "git push -u origin day4/refund-approval",
        "git add . && git commit -m 'Add hooks' && git push",
        "git status; git push",
        "git status\ngit push",
        'git -C "C:/some folder/repo" push',
        "git -c push.default=current push",
        "GIT_TRACE=1 git push",
        "git commit -F - <<'EOF' && git push\nAdd hooks\nEOF",
        "if true; then git push; fi",
        "timeout 60 git push",
        "timeout -k 5 60 git push",
        "git --git-dir .git push",
        "# it's ready\ngit push origin 'main'",
        "gh pr create --title 'Day 4'",
    ],
)
def test_sharing_code_needs_the_checks(command):
    assert push_hook.shares_code(command)


@pytest.mark.parametrize(
    "command",
    [
        "git commit -m 'WIP'",
        "git commit -m 'Run the tests before git push'",
        'git commit -m "Notes; git push comes later"',
        "git commit -F - <<'EOF'\nAdd hooks\n\ngit push now runs the tests\nEOF",
        "git commit -m @'\nAdd hooks\ngit push now runs the tests\n'@",
        "git stash push",
        "git commit -F - <<'EOF' && git status\nAdd hooks\n\ngit push comes later\nEOF",
        "git status  # then git push",
        "# first the tests; git push comes later",
        "git log --grep push",
        "gh pr view 3",
        "echo git push",
        "",
    ],
)
def test_other_commands_run_straight_away(command):
    assert not push_hook.shares_code(command)


@pytest.mark.parametrize(("check_result", "hook_result"), [(0, 0), (1, 2)])
def test_a_push_is_blocked_only_if_the_checks_fail(monkeypatch, check_result, hook_result):
    send(monkeypatch, command="git push")
    monkeypatch.setattr(push_hook.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, check_result))
    assert push_hook.main() == hook_result


def test_a_push_is_blocked_if_the_checks_take_too_long(monkeypatch):
    def too_slow(*args, **kwargs):
        raise subprocess.TimeoutExpired("check.py", 540)

    send(monkeypatch, command="git push")
    monkeypatch.setattr(push_hook.subprocess, "run", too_slow)
    assert push_hook.main() == 2


def test_an_edited_file_is_formatted(monkeypatch, tmp_path):
    monkeypatch.setattr(format_hook, "ROOT", tmp_path)
    file = tmp_path / "messy.py"
    file.write_text("x = {  'a':1 }\n")
    send(monkeypatch, file_path=str(file))
    assert format_hook.main() == 0
    assert file.read_text() == 'x = {"a": 1}\n'


def test_an_unused_import_is_reported_but_kept(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(format_hook, "ROOT", tmp_path)
    file = tmp_path / "half_done.py"
    file.write_text("import json\n")
    send(monkeypatch, file_path=str(file))
    assert format_hook.main() == 2
    assert "F401" in capsys.readouterr().err
    assert file.read_text() == "import json\n"


def test_other_files_are_left_alone(monkeypatch, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("x = {  'a':1 }\n")
    for path in (outside, HOOKS.parent / "settings.json"):
        send(monkeypatch, file_path=str(path))
        assert format_hook.main() == 0
    assert outside.read_text() == "x = {  'a':1 }\n"
