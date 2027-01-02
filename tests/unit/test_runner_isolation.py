import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import List

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_COMPOSE = REPO_ROOT / "deploy" / "docker-compose.test.yml"
ISOLATED_PREFIX = "compose --project-name tangerina-test --file deploy/docker-compose.test.yml "
RUNNER_COMMANDS = ["all", "unit", "integration", "watch", "coverage", "build", "clean"]


def _record_docker_calls(workdir: Path, command: str) -> List[str]:
    shutil.copy(REPO_ROOT / "test.sh", workdir / "test.sh")
    bin_dir = workdir / "bin"
    bin_dir.mkdir()
    log = workdir / "calls.log"
    for name in ("docker", "docker-compose", "xdg-open", "open"):
        stub = bin_dir / name
        stub.write_text(f'#!/bin/sh\necho "{name} $*" >> "{log}"\n')
        stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    subprocess.run(["bash", str(workdir / "test.sh"), command], env=env, check=True, capture_output=True)
    return [line for line in log.read_text().splitlines() if line.startswith("docker")]


@pytest.mark.parametrize("command", RUNNER_COMMANDS)
def test_runner_targets_only_the_test_project(tmp_path, command):
    calls = _record_docker_calls(tmp_path, command)
    assert calls
    services = TEST_COMPOSE.read_text(encoding="utf-8")
    for call in calls:
        assert call.startswith(f"docker {ISOLATED_PREFIX}"), call
        service = call.split()[-1]
        if service.startswith("tangerina-"):
            assert re.search(rf"^  {service}:$", services, re.MULTILINE), service


def test_every_runner_command_is_covered():
    usage = re.search(r"\{([a-z|]+)\}", (REPO_ROOT / "test.sh").read_text(encoding="utf-8"))
    assert usage and sorted(usage.group(1).split("|")) == sorted(RUNNER_COMMANDS)


def test_makefile_delegates_to_runner():
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "docker" not in makefile
    assert set(re.findall(r"\./test\.sh (\w+)", makefile)) <= set(RUNNER_COMMANDS)


def test_test_compose_shares_no_resources():
    text = TEST_COMPOSE.read_text(encoding="utf-8")
    assert re.search(r"^name: tangerina-test$", text, re.MULTILINE)
    assert not re.search(r"^(volumes|networks|include):", text, re.MULTILINE)
    assert not re.search(r"^\s+(container_name|extends|external|ports|network_mode|volumes_from):", text, re.MULTILINE)
    for source in re.findall(r"^\s+- ([^\s:]+):/", text, re.MULTILINE):
        assert source.startswith("../"), f"{source} is not a bind mount"


def test_app_compose_has_no_test_services():
    text = (REPO_ROOT / "deploy" / "docker-compose.yaml").read_text(encoding="utf-8")
    assert not re.search(r"^  tangerina-test", text, re.MULTILINE)
