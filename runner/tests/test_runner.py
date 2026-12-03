from pathlib import Path

from fastapi.testclient import TestClient

from lmh_runner.app import create_app
from lmh_runner.backend import LlamaServerBackend
from lmh_runner.config import ModelSpec, RunnerConfig, RunnerSettings


def make_config(tmp_path: Path) -> RunnerConfig:
    (tmp_path / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"")
    (tmp_path / "draft-8b.gguf").write_bytes(b"")
    (tmp_path / "mmproj-f16.gguf").write_bytes(b"")
    (tmp_path / "big-00002-of-00002.gguf").write_bytes(b"")
    (tmp_path / "big-00001-of-00002.gguf").write_bytes(b"")
    cfg = RunnerConfig(
        runner=RunnerSettings(models_dirs=[tmp_path], api_key="secret", logs_dir=tmp_path / "logs"),
        models={"apertus": ModelSpec(name="apertus", path=tmp_path / "a.gguf", aliases=["ap"])},
    )
    cfg.discover()
    return cfg


def test_discovery(tmp_path):
    cfg = make_config(tmp_path)
    assert set(cfg.models) == {"apertus", "qwen3-8b-q4_k_m", "draft-8b", "big"}
    assert cfg.models["draft-8b"].hidden
    assert cfg.find("ap").name == "apertus"


def test_command(tmp_path):
    cfg = make_config(tmp_path)
    spec = cfg.models["apertus"].model_copy(update={"draft": Path("d.gguf"), "args": ["--foo"]})
    cmd = LlamaServerBackend(spec, cfg.runner, 18100).command()
    assert cmd[cmd.index("--port") + 1] == "18100"
    assert "--jinja" in cmd and "-md" in cmd and cmd[-1] == "--foo"


def test_auth_and_listing(tmp_path):
    with TestClient(create_app(make_config(tmp_path))) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/v1/models").status_code == 401
        r = c.get("/v1/models", headers={"Authorization": "Bearer secret"})
        ids = {m["id"] for m in r.json()["data"]}
        assert "draft-8b" not in ids and "apertus" in ids
        r = c.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={"model": "nope", "messages": []},
        )
        assert r.status_code == 404


def test_update_model_persists(tmp_path):
    toml = tmp_path / "runner.toml"
    toml.write_text('[runner]\napi_key = "k"\n[models.m]\npath = "a.gguf"\nctx = 4096\n')
    cfg = RunnerConfig.load(toml)
    with TestClient(create_app(cfg)) as c:
        h = {"Authorization": "Bearer k"}
        r = c.patch("/runner/models/m", headers=h, json={"ctx": 8192, "args": ["-sp"]})
        assert r.status_code == 200 and r.json()["model"]["ctx"] == 8192
        assert c.patch("/runner/models/m", headers=h, json={"bogus": 1}).status_code == 422
    again = RunnerConfig.load(toml)
    assert again.models["m"].ctx == 8192 and again.models["m"].args == ["-sp"]
