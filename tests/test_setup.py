"""Exercise setup failures without installing packages or touching the real venv."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SETUP_SCRIPT = Path(__file__).resolve().parents[1] / "setup.sh"
INSTALL_STAGES = ["upgrade", "requirements", "project", "torch", "pyg"]
MOCK_PYTHON = r"""
printf '%s\t%s\n' "$kind" "$*" >> "$SETUP_TEST_TRACE"
if [[ $kind == global ]]; then
  exit 99
fi
if [[ $kind == bootstrap ]]; then
  if [[ $1 == -c ]]; then
    exit "${SETUP_TEST_BAD_BOOTSTRAP:-0}"
  fi
  if [[ $* == '-m venv .venv' ]]; then
    mkdir -p .venv/bin
    printf 'preserve me' > .venv/sentinel
    if [[ ${SETUP_TEST_FAIL_CREATION:-0} == 1 ]]; then
      exit 1
    fi
    cp "$SETUP_TEST_VENV_TEMPLATE" .venv/bin/python
    chmod +x .venv/bin/python
    exit 0
  fi
  exit 98
fi
if [[ $* == '-m pip --version' ]]; then
  exit "${SETUP_TEST_BAD_PIP:-0}"
fi
if [[ $1 == -m && $2 == pip && $3 == install ]]; then
  case " $* " in
    *' --upgrade pip '*) stage=upgrade ;;
    *' -r requirements.txt '*) stage=requirements ;;
    *' -e . '*) stage=project ;;
    *' install torch '*) stage=torch ;;
    *' install torch_geometric '*) stage=pyg ;;
    *) exit 97 ;;
  esac
  printf '%s\n' "$stage" >> "$SETUP_TEST_INSTALLS"
  if [[ $stage == "${SETUP_TEST_FAIL_INSTALL:-}" ]]; then
    exit 1
  fi
  case $stage in
    torch) touch "$SETUP_TEST_TORCH_INSTALLED" ;;
    pyg) touch "$SETUP_TEST_PYG_INSTALLED" ;;
  esac
  exit 0
fi
if [[ $1 == -c ]]; then
  case $2 in
    'import torch')
      [[ ${SETUP_TEST_MISSING_OPTIONAL:-0} == 0 || -f $SETUP_TEST_TORCH_INSTALLED ]]
      exit $? ;;
    'import torch_geometric')
      [[ ${SETUP_TEST_MISSING_OPTIONAL:-0} == 0 || -f $SETUP_TEST_PYG_INSTALLED ]]
      exit $? ;;
    *'torch_geometric.__version__'*) printf '2.6.0\n' ;;
    *'torch.__version__'*) printf '2.5.0\n' ;;
    *'get_device_name'*) printf 'test GPU\n' ;;
    *'total_memory'*) printf '24\n' ;;
    *'print('*'sys.version_info'*) printf '3.11.0\n' ;;
  esac
  exit 0
fi
exit 96
"""


def find_bash():
    candidates = []
    if os.name == "nt":
        candidates.extend(
            [
                Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "Git/bin/bash.exe",
                Path(os.environ.get("LOCALAPPDATA", "C:/missing")) / "Programs/Git/bin/bash.exe",
            ]
        )
    if executable := shutil.which("bash"):
        candidates.append(Path(executable))
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            result = subprocess.run(
                [str(candidate), "--noprofile", "--norc", "-c", "printf setup-test-bash"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0 and result.stdout == "setup-test-bash":
            return str(candidate)
    raise unittest.SkipTest("setup.sh safety tests require a working Bash")


def write_executable(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + content, encoding="utf-8", newline="\n")
    path.chmod(0o755)


class SetupSandbox:
    def __init__(self, directory, bash):
        self.directory = directory
        self.bash = bash
        self.trace = directory / "calls.log"
        self.install_log = directory / "installs.log"
        self.bin = directory / "mock-bin"
        (directory / "setup.sh").write_text(
            SETUP_SCRIPT.read_text(encoding="utf-8"), encoding="utf-8", newline="\n"
        )
        self.template = directory / "venv-python"
        write_executable(self.template, "kind=venv\n" + MOCK_PYTHON)
        write_executable(self.bin / "bootstrap-python", "kind=bootstrap\n" + MOCK_PYTHON)
        for name in ("python", "python3"):
            write_executable(self.bin / name, "kind=global\n" + MOCK_PYTHON)
        write_executable(self.bin / "java", "printf 'openjdk version \"21.0.1\"\\n' >&2\n")
        for name in ("joern-parse", "joern-export"):
            write_executable(self.bin / name, "exit 0\n")

    def existing_venv(self):
        write_executable(self.directory / ".venv/bin/python", "kind=venv\n" + MOCK_PYTHON)
        write_executable(
            self.directory / ".venv/bin/activate",
            'printf "activation\\n" >> "$SETUP_TEST_TRACE"\nexit 95\n',
        )
        sentinel = self.directory / ".venv/sentinel"
        sentinel.write_text("preserve me", encoding="utf-8")
        return sentinel

    def run(self, **options):
        env = os.environ.copy()
        env.update(
            {
                "PYTHON": "bootstrap-python",
                "SETUP_TEST_TRACE": self.trace.as_posix(),
                "SETUP_TEST_INSTALLS": self.install_log.as_posix(),
                "SETUP_TEST_VENV_TEMPLATE": self.template.as_posix(),
                "SETUP_TEST_TORCH_INSTALLED": (self.directory / "torch-installed").as_posix(),
                "SETUP_TEST_PYG_INSTALLED": (self.directory / "pyg-installed").as_posix(),
            }
        )
        env.update(options)
        # Limit lookup to our mocks and the shell's utilities, never the host's Python.
        return subprocess.run(
            [
                self.bash,
                "--noprofile",
                "--norc",
                "-c",
                'export PATH="$PWD/mock-bin:/usr/bin:/bin"; exec /bin/bash ./setup.sh',
            ],
            cwd=self.directory,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    @property
    def calls(self):
        return self.trace.read_text(encoding="utf-8").splitlines() if self.trace.exists() else []

    @property
    def installs(self):
        if not self.install_log.exists():
            return []
        return self.install_log.read_text(encoding="utf-8").splitlines()


def assert_not_ready(result):
    assert result.returncode != 0, result.stdout + result.stderr
    assert "not ready" in result.stdout, result.stdout + result.stderr


def assert_no_global_python(sandbox):
    assert not any(call.startswith(("global\t", "activation")) for call in sandbox.calls)


class TestSetupSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bash = find_bash()

    def make_sandbox(self):
        temporary = tempfile.TemporaryDirectory(prefix="setup safety ")
        self.addCleanup(temporary.cleanup)
        return SetupSandbox(Path(temporary.name), self.bash)

    def test_unusable_existing_venv_is_preserved(self):
        sandbox = self.make_sandbox()
        sentinel = sandbox.existing_venv()

        result = sandbox.run(SETUP_TEST_BAD_PIP="1")

        assert_not_ready(result)
        assert sentinel.read_text(encoding="utf-8") == "preserve me"
        assert sandbox.installs == []
        assert not any("-m venv" in call for call in sandbox.calls)
        assert_no_global_python(sandbox)

    def test_missing_bootstrap_interpreter_does_not_install(self):
        sandbox = self.make_sandbox()

        result = sandbox.run(PYTHON="missing-python-for-setup-test")

        assert_not_ready(result)
        assert sandbox.installs == []
        assert_no_global_python(sandbox)

    def test_failed_venv_creation_does_not_install_or_delete_partial_venv(self):
        sandbox = self.make_sandbox()

        result = sandbox.run(SETUP_TEST_FAIL_CREATION="1")

        assert_not_ready(result)
        assert (sandbox.directory / ".venv/sentinel").read_text(encoding="utf-8") == "preserve me"
        assert sandbox.installs == []
        assert_no_global_python(sandbox)

    def test_unsupported_bootstrap_interpreter_does_not_create_venv(self):
        sandbox = self.make_sandbox()

        result = sandbox.run(SETUP_TEST_BAD_BOOTSTRAP="1")

        assert_not_ready(result)
        assert not any("-m venv" in call for call in sandbox.calls)
        assert sandbox.installs == []
        assert_no_global_python(sandbox)

    @unittest.skipUnless(os.name == "posix", "requires a POSIX Python interpreter")
    def test_real_interpreter_outside_venv_is_rejected_before_pip(self):
        sandbox = self.make_sandbox()
        venv_bin = sandbox.directory / ".venv/bin"
        venv_bin.mkdir(parents=True)
        (venv_bin / "python").symlink_to(sys.executable)
        # If isolation validation regresses, this module intercepts -m pip so
        # the regression test still cannot install anything into the host.
        (sandbox.directory / "pip.py").write_text(
            'from pathlib import Path\nPath("unexpected-pip").touch()\nraise SystemExit(1)\n',
            encoding="utf-8",
        )

        result = sandbox.run()

        assert_not_ready(result)
        assert ".venv is not a valid" in result.stdout
        assert not (sandbox.directory / "unexpected-pip").exists()
        assert sandbox.installs == []
        assert_no_global_python(sandbox)

    def test_success_uses_venv_python_without_activation(self):
        for existing in (False, True):
            with self.subTest(existing=existing):
                sandbox = self.make_sandbox()
                if existing:
                    sandbox.existing_venv()

                result = sandbox.run(SETUP_TEST_MISSING_OPTIONAL="1")

                assert result.returncode == 0, result.stdout + result.stderr
                assert "ready." in result.stdout
                assert "not ready" not in result.stdout
                assert sandbox.installs == INSTALL_STAGES
                assert any(call.startswith("venv\t-c import torch") for call in sandbox.calls)
                assert_no_global_python(sandbox)

    def test_failed_install_is_not_ready_and_stops_later_installs(self):
        for failed_stage in INSTALL_STAGES:
            with self.subTest(failed_stage=failed_stage):
                sandbox = self.make_sandbox()
                sandbox.existing_venv()

                result = sandbox.run(
                    SETUP_TEST_MISSING_OPTIONAL="1", SETUP_TEST_FAIL_INSTALL=failed_stage
                )

                assert_not_ready(result)
                assert sandbox.installs == INSTALL_STAGES[: INSTALL_STAGES.index(failed_stage) + 1]
                assert_no_global_python(sandbox)

    def test_install_failure_is_not_hidden_by_healthy_dependencies(self):
        for failed_stage in INSTALL_STAGES[:3]:
            with self.subTest(failed_stage=failed_stage):
                sandbox = self.make_sandbox()
                sandbox.existing_venv()

                result = sandbox.run(SETUP_TEST_FAIL_INSTALL=failed_stage)

                assert_not_ready(result)
                assert sandbox.installs == INSTALL_STAGES[: INSTALL_STAGES.index(failed_stage) + 1]
                assert_no_global_python(sandbox)


if __name__ == "__main__":
    unittest.main()
