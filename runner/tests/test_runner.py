import json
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


def test_rerank_models_are_pinned_and_flagged(tmp_path):
    (tmp_path / "bge-reranker-v2-m3-Q8_0.gguf").write_bytes(b"")
    cfg = make_config(tmp_path)
    spec = cfg.models["bge-reranker-v2-m3-q8_0"]
    assert spec.kind == "rerank" and spec.pinned
    cmd = LlamaServerBackend(spec, cfg.runner, 18101).command()
    assert "--reranking" in cmd and "--reasoning-format" not in cmd


async def test_pinned_models_are_not_evicted(tmp_path):
    from lmh_runner.manager import ModelManager

    cfg = make_config(tmp_path)
    mgr = ModelManager(cfg)

    class Fake:
        def __init__(self, spec, last_used):
            self.spec, self.last_used, self.in_flight, self.stopped = spec, last_used, 0, False

        async def stop(self):
            self.stopped = True

    pinned = Fake(ModelSpec(name="rr", kind="rerank", pinned=True), 0)
    chat = Fake(cfg.models["apertus"], 1)
    mgr.backends = {"rr": pinned, "apertus": chat}
    await mgr._make_room()
    assert "rr" in mgr.backends and not pinned.stopped
    assert chat.stopped and "apertus" not in mgr.backends


async def test_eviction_spares_busy_models(tmp_path):
    import pytest

    from lmh_runner.backend import BackendError
    from lmh_runner.manager import ModelManager

    cfg = make_config(tmp_path)
    cfg.runner.max_loaded = 2
    mgr = ModelManager(cfg)

    class Fake:
        def __init__(self, name, last_used, in_flight):
            self.spec = ModelSpec(name=name)
            self.last_used, self.in_flight, self.stopped = last_used, in_flight, False

        async def stop(self):
            self.stopped = True

    busy, idle = Fake("busy", 0, 1), Fake("idle", 5, 0)
    mgr.backends = {"busy": busy, "idle": idle}
    assert await mgr._make_room()  # the older model is busy: the idle one goes
    assert idle.stopped and not busy.stopped
    # Only busy models left: no room now; a load waits, then refuses (never kills).
    mgr.backends = {"busy": busy, "busy2": Fake("busy2", 1, 1)}
    assert not await mgr._make_room()
    cfg.models["new"] = ModelSpec(name="new", path=tmp_path / "new.gguf")
    cfg.runner.evict_wait_s = 0.01
    with pytest.raises(BackendError, match="busy"):
        await mgr.ensure_loaded("new")
    assert not busy.stopped


def test_pull_accepts_json_body(tmp_path):
    with TestClient(create_app(make_config(tmp_path))) as c:
        r = c.post(
            "/runner/pull",
            json={"repo": "x/y", "filename": "z.gguf"},
            headers={"Authorization": "Bearer secret"},
        )
        assert r.status_code == 200, r.text


async def test_vram_check_refuses_when_gpu_is_full(tmp_path, monkeypatch):
    import pytest

    from lmh_runner import manager as mgr_mod
    from lmh_runner.backend import BackendError

    cfg = make_config(tmp_path)
    (tmp_path / "a.gguf").write_bytes(b"x" * 2048)
    spec = cfg.models["apertus"]
    assert mgr_mod.estimate_vram_mib(spec) == pytest.approx(1024, abs=1)

    async def full_gpu(timeout=8.0):
        return [{"memory_total_mib": 16000, "memory_used_mib": 15500}]

    monkeypatch.setattr(mgr_mod, "gpu_stats", full_gpu)
    with pytest.raises(BackendError, match="not enough free VRAM"):
        await mgr_mod.ModelManager(cfg)._check_vram(spec)

    async def roomy_gpu(timeout=8.0):
        return [{"memory_total_mib": 16000, "memory_used_mib": 1000}]

    monkeypatch.setattr(mgr_mod, "gpu_stats", roomy_gpu)
    await mgr_mod.ModelManager(cfg)._check_vram(spec)  # no error


def test_overrides_merge_onto_discovered_models(tmp_path):
    import json

    models = tmp_path / "models"
    models.mkdir()
    (models / "bge-reranker-v2-m3-Q8_0.gguf").write_bytes(b"")
    toml = tmp_path / "runner.toml"
    toml.write_text(f'[runner]\nmodels_dirs = ["{models.as_posix()}"]\n')
    (tmp_path / "runner.overrides.json").write_text(
        json.dumps({"bge-reranker-v2-m3-q8_0": {"ctx": 4096, "aliases": ["reranker"]}})
    )
    cfg = RunnerConfig.load(toml)
    spec = cfg.find("reranker")
    assert spec is not None and spec.ctx == 4096
    assert spec.path is not None and spec.kind == "rerank" and spec.pinned


def test_overrides_file_with_bom_or_garbage(tmp_path):
    toml = tmp_path / "runner.toml"
    toml.write_text("[runner]\n")
    ov = tmp_path / "runner.overrides.json"
    gguf = tmp_path / "x.gguf"
    gguf.write_bytes(b"")
    body = json.dumps({"x": {"ctx": 2048, "path": str(gguf)}, "ghost": {"ctx": 1}})
    ov.write_bytes(b"\xef\xbb\xbf" + body.encode())
    models = RunnerConfig.load(toml).models
    assert models["x"].ctx == 2048
    assert "ghost" not in models  # override-only model without a file: ignored
    ov.write_text("not json")
    assert "x" not in RunnerConfig.load(toml).models
