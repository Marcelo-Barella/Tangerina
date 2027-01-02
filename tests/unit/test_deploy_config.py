import ast
import re
import shlex
from pathlib import Path, PurePosixPath
from typing import Iterator, List, Set

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = REPO_ROOT / "deploy"
WHISPER_DIR = DEPLOY_DIR / "whisper"
PROD_COMPOSE = REPO_ROOT / "docker-compose.prod.yaml"
COMPOSE_FILES = sorted([*DEPLOY_DIR.rglob("docker-compose*.y*ml"), PROD_COMPOSE])
LOCALHOST_PORT = re.compile(r"^\$\{TANGERINA_BIND_ADDRESS:-127\.0\.0\.1\}:\d+:\d+$")


def _published_ports(compose_file: Path) -> List[str]:
    ports: List[str] = []
    block_indent = None
    for line in compose_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if stripped == "ports:":
            block_indent = indent
            continue
        if block_indent is None or not stripped or stripped.startswith("#"):
            continue
        if indent <= block_indent and not stripped.startswith("-"):
            block_indent = None
            continue
        ports.append(stripped.lstrip("-").strip().strip("\"'"))
    return ports


def _module_file(module: str) -> List[Path]:
    parts = module.split(".")
    found = [REPO_ROOT.joinpath(*parts[:depth], "__init__.py") for depth in range(1, len(parts) + 1)]
    found.append(REPO_ROOT.joinpath(*parts).with_suffix(".py"))
    return [path for path in found if path.is_file()]


def _imported_modules(source: Path) -> Iterator[str]:
    package = list(source.relative_to(REPO_ROOT).parts[:-1])
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join([*base, *([node.module] if node.module else [])])
            yield module
            yield from (f"{module}.{alias.name}" for alias in node.names)


def _repo_dependencies(entry: Path) -> Set[Path]:
    seen: Set[Path] = set()
    pending = [entry]
    while pending:
        for module in _imported_modules(pending.pop()):
            for path in _module_file(module):
                if path not in seen:
                    seen.add(path)
                    pending.append(path)
    return seen


def _copied_sources(dockerfile: Path) -> List[PurePosixPath]:
    text = re.sub(r"\\\n", " ", dockerfile.read_text(encoding="utf-8"))
    sources: List[PurePosixPath] = []
    for line in text.splitlines():
        if not line.strip().upper().startswith("COPY "):
            continue
        args = shlex.split(line)[1:]
        if any(arg.startswith("--from") for arg in args):
            continue
        sources.extend(PurePosixPath(arg) for arg in args[:-1] if not arg.startswith("--"))
    return sources


def _is_copied(path: PurePosixPath, sources: List[PurePosixPath]) -> bool:
    return any(
        source == PurePosixPath(".") or path == source or source in path.parents or path.match(str(source))
        for source in sources
    )


@pytest.mark.parametrize("compose_file", COMPOSE_FILES, ids=lambda path: str(path.relative_to(REPO_ROOT)))
def test_published_ports_default_to_localhost(compose_file):
    for port in _published_ports(compose_file):
        assert LOCALHOST_PORT.match(port), f"{port} in {compose_file.name} is not bound to localhost by default"


def test_port_parser_finds_published_ports():
    assert len(_published_ports(DEPLOY_DIR / "docker-compose.yaml")) >= 2


def test_production_compose_defines_core_services():
    text = PROD_COMPOSE.read_text(encoding="utf-8")
    for service in ("tangerina-bot", "piper-tts", "whisper-asr"):
        assert re.search(rf"^  {service}:$", text, re.MULTILINE)
    assert "cpus: ${WHISPER_CPU_LIMIT:-" in text
    assert "PIPER_API_URL: ${PIPER_API_URL:-http://piper-tts:5001}" in text
    assert "WHISPER_API_URL: ${WHISPER_API_URL:-http://whisper-asr:5002}" in text


def test_whisper_image_contains_imported_modules():
    dependencies = _repo_dependencies(WHISPER_DIR / "server.py")
    assert REPO_ROOT / "features" / "voice" / "whisper_stt.py" in dependencies
    sources = _copied_sources(WHISPER_DIR / "Dockerfile")
    missing = sorted(
        str(path.relative_to(REPO_ROOT))
        for path in dependencies
        if not _is_copied(PurePosixPath(path.relative_to(REPO_ROOT).as_posix()), sources)
    )
    assert not missing, f"deploy/whisper/Dockerfile does not COPY: {', '.join(missing)}"
