import importlib.util
import os
import sys
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WHISPER_SERVER_PATH = REPO_ROOT / "deploy" / "whisper" / "server.py"
OPENAI_SIDECAR_ENV = {"WHISPER_SIDECAR_PROVIDER": "openai-api", "OPENAI_API_KEY": "sk-test"}


def _load_whisper_server(env: dict):
    for key in list(sys.modules):
        if key in ("whisper_server", "server") or key.startswith("whisper_server."):
            del sys.modules[key]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    with patch.dict(os.environ, env, clear=True):
        spec = importlib.util.spec_from_file_location("whisper_server", WHISPER_SERVER_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _cleanup_whisper_server_import():
    yield
    for key in list(sys.modules):
        if key in ("whisper_server", "server") or key.startswith("whisper_server."):
            del sys.modules[key]


@pytest.mark.unit
class TestWhisperServerHealth:
    def test_health_reports_openai_api_when_selected(self):
        module = _load_whisper_server(OPENAI_SIDECAR_ENV)
        client = module.app.test_client()
        response = client.get("/health")
        assert response.status_code == 200
        assert response.get_json() == {"status": "ok", "provider": "openai-api"}

    def test_health_reports_local_without_key(self):
        module = _load_whisper_server({})
        with patch.object(module, "whisper", MagicMock()):
            client = module.app.test_client()
            response = client.get("/health")
        assert response.status_code == 200
        assert response.get_json() == {"status": "ok", "provider": "local"}

    @pytest.mark.parametrize("provider", ["", "sidecar", "openai-api", "xai", "grok"])
    def test_health_reports_local_with_openai_key(self, provider):
        module = _load_whisper_server({"OPENAI_API_KEY": "sk-test", "WHISPER_PROVIDER": provider})
        with patch.object(module, "whisper", MagicMock()):
            response = module.app.test_client().get("/health")
        assert response.get_json() == {"status": "ok", "provider": "local"}

    @pytest.mark.parametrize("value,expected", [("", "local"), ("  ", "local"), ("local", "local"), (" OpenAI-API ", "openai-api")])
    def test_provider_normalization(self, value, expected):
        module = _load_whisper_server({"WHISPER_SIDECAR_PROVIDER": value, "OPENAI_API_KEY": "sk-test"})
        assert module.WHISPER_SIDECAR_PROVIDER == expected

    def test_unknown_provider_is_rejected(self):
        with pytest.raises(ValueError, match="Invalid WHISPER_SIDECAR_PROVIDER"):
            _load_whisper_server({"WHISPER_SIDECAR_PROVIDER": "openai"})

    @pytest.mark.parametrize("key", ["", "   "])
    def test_openai_api_requires_key(self, key):
        with pytest.raises(ValueError, match="requires OPENAI_API_KEY"):
            _load_whisper_server({"WHISPER_SIDECAR_PROVIDER": "openai-api", "OPENAI_API_KEY": key})

    def test_health_503_when_no_backend(self):
        module = _load_whisper_server({})
        with patch.object(module, "whisper", None):
            client = module.app.test_client()
            response = client.get("/health")
        assert response.status_code == 503


@pytest.mark.unit
class TestWhisperServerTranscribe:
    def test_transcribe_requires_file(self):
        module = _load_whisper_server({"OPENAI_API_KEY": "sk-test"})
        client = module.app.test_client()
        response = client.post("/transcribe")
        assert response.status_code == 400
        assert response.get_json()["error"] == "Missing 'file' upload"

    def test_transcribe_uses_openai_api_when_selected(self):
        module = _load_whisper_server(OPENAI_SIDECAR_ENV)
        mock_client = MagicMock()
        with patch.object(module, "transcribe_openai_whisper", return_value="toca música") as transcribe:
            with patch.object(module, "_get_openai_client", return_value=mock_client):
                client = module.app.test_client()
                response = client.post(
                    "/transcribe",
                    data={
                        "file": (BytesIO(b"RIFF"), "audio.wav"),
                        "prompt": "test prompt",
                    },
                    content_type="multipart/form-data",
                )
        assert response.status_code == 200
        assert response.get_json() == {"text": "toca música"}
        transcribe.assert_called_once()
        _args, kwargs = transcribe.call_args
        assert kwargs["language"] == "pt"
        assert kwargs["prompt"] == "test prompt"

    @pytest.mark.parametrize("env", [{}, {"OPENAI_API_KEY": "sk-test"}])
    def test_transcribe_uses_local_by_default(self, env):
        module = _load_whisper_server(env)
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {"text": "local text"}
        with patch.object(module, "_load_local_model", return_value=mock_model):
            client = module.app.test_client()
            response = client.post(
                "/transcribe",
                data={"file": (BytesIO(b"RIFF"), "audio.wav")},
                content_type="multipart/form-data",
            )
        assert response.status_code == 200
        assert response.get_json() == {"text": "local text"}


@pytest.mark.unit
def test_pcm_rms_without_audioop():
    module = _load_whisper_server({})
    assert module._pcm_rms(b"\x64\x00\x9c\xff" * 10, 2) == 100
    assert module._pcm_rms(b"", 2) == 0
    assert module._pcm_rms(b"\x00", 1) is None
    assert "audioop" not in WHISPER_SERVER_PATH.read_text(encoding="utf-8")


@pytest.mark.unit
@pytest.mark.parametrize("env,expected", [
    ({"OPENAI_API_KEY": "sk-test"}, "base"),
    ({"OPENAI_API_KEY": "sk-test", "WHISPER_MODEL": "small"}, "small"),
    ({**OPENAI_SIDECAR_ENV}, "whisper-1"),
])
def test_bot_reports_sidecar_model(env, expected):
    from features.voice_perf import whisper_sidecar_model

    with patch.dict(os.environ, env, clear=True):
        assert whisper_sidecar_model() == expected


def _cgroup_server(tmp_path, files):
    module = _load_whisper_server({})
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    module.CGROUP_ROOT = tmp_path
    return module


@pytest.mark.unit
class TestWhisperServerThreads:
    @pytest.mark.parametrize("files,expected", [
        ({}, None),
        ({"cpu.max": "max 100000\n"}, None),
        ({"cpu.max": "300000 100000\n"}, 3.0),
        ({"cpu/cpu.cfs_quota_us": "-1\n", "cpu/cpu.cfs_period_us": "100000\n"}, None),
        ({"cpu/cpu.cfs_quota_us": "150000\n", "cpu/cpu.cfs_period_us": "100000\n"}, 1.5),
    ])
    def test_cpu_quota(self, tmp_path, files, expected):
        assert _cgroup_server(tmp_path, files)._cpu_quota() == expected

    @pytest.mark.parametrize("cpu_max,expected", [
        ("300000 100000", 3),
        ("250000 100000", 2),
        ("50000 100000", 1),
        ("800000 100000", None),
        ("max 100000", None),
    ])
    def test_model_load_matches_threads_to_quota(self, tmp_path, cpu_max, expected):
        module = _cgroup_server(tmp_path, {"cpu.max": cpu_max})
        torch = MagicMock()
        torch.get_num_threads.return_value = 4
        with patch.dict(sys.modules, {"torch": torch}), patch.object(module, "whisper", MagicMock()):
            module._load_local_model()
        if expected is None:
            torch.set_num_threads.assert_not_called()
        else:
            torch.set_num_threads.assert_called_once_with(expected)
