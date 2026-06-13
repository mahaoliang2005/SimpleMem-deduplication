import subprocess
import sys


def test_cli_help():
    result = subprocess.run(
        [sys.executable, "tests/eval/cli.py", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "mvp" in result.stdout
