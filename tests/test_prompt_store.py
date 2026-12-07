"""Tests for the editable prompt store and its wiring into runners."""
import asyncio

import pytest

from aegis import prompt_store
from aegis.models.runners.deep_scan import DeepScanRunner
from aegis.models.runners.judge import JudgeRunner
from aegis.prompt_store import PromptStore, render_template


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = PromptStore(str(tmp_path / "prompts.json"))
    monkeypatch.setattr(prompt_store, "_default_store", s)
    return s


class _Provider:
    """Cloud-style provider that records what it was sent."""

    def __init__(self):
        self.calls = []

    def generate(self, prompt, system_prompt=None):
        self.calls.append((prompt, system_prompt))
        return '{"findings": []}'


class _Parser:
    def parse(self, raw, context=None):
        from aegis.models.schema import ParserResult
        return ParserResult(findings=[])


def test_defaults_until_overridden(store):
    assert store.get("deep_scan.user") == DeepScanRunner.DEFAULT_PROMPT_TEMPLATE
    assert not store.is_modified("deep_scan.user")
    assert {p["key"] for p in store.list()} == set(prompt_store.PROMPT_SPECS)


def test_override_persists_and_resets(store, tmp_path):
    store.set("deep_scan.user", "Hunt for bugs:\n{code}")
    assert store.is_modified("deep_scan.user")
    # A second store on the same file sees it (i.e. it survives a restart).
    assert PromptStore(str(tmp_path / "prompts.json")).get("deep_scan.user") == "Hunt for bugs:\n{code}"
    store.reset("deep_scan.user")
    assert store.get("deep_scan.user") == DeepScanRunner.DEFAULT_PROMPT_TEMPLATE


def test_saving_default_text_clears_override(store):
    store.set("deep_scan.user", "x {code}")
    store.set("deep_scan.user", DeepScanRunner.DEFAULT_PROMPT_TEMPLATE)
    assert not store.is_modified("deep_scan.user")


def test_validation(store):
    with pytest.raises(ValueError, match="{code}"):
        store.set("deep_scan.user", "no placeholder here")
    with pytest.raises(ValueError, match="{findings_json}"):
        store.set("judge.user", "decide")
    with pytest.raises(ValueError):
        store.set("deep_scan.system", "   ")
    with pytest.raises(KeyError):
        store.set("nope", "text")


def test_corrupt_file_falls_back_to_defaults(store):
    store.path.write_text("{not json", encoding="utf-8")
    assert store.get("judge.user") == JudgeRunner.DEFAULT_PROMPT_TEMPLATE


def test_render_handles_raw_json_braces_and_code_braces():
    # Hand-edited template: raw JSON braces would make str.format raise.
    tmpl = 'Return {"findings": []} or {{"findings": [1]}}.\nCode:\n{code}'
    out = render_template(tmpl, code="{{ user.name }} {x}", file_path="t.html")
    assert 'Return {"findings": []} or {"findings": [1]}.' in out
    assert out.endswith("{{ user.name }} {x}")  # code is never re-parsed


def test_deep_scan_runner_uses_live_override(store):
    provider = _Provider()
    runner = DeepScanRunner(provider, _Parser(), config={"model_name": "gpt"})
    ctx = {"code": "print(1)", "file_path": "a.py"}

    asyncio.run(runner.run("print(1)", dict(ctx)))
    assert "Audit the code below" in provider.calls[-1][0]
    assert "  1 | print(1)" in provider.calls[-1][0]  # real file line numbers

    # Edit after the runner exists: the next call must pick it up.
    store.set("deep_scan.user", "CUSTOM AUDIT of {file_path}:\n{code}")
    store.set("deep_scan.system", "You are a terse auditor.")
    asyncio.run(runner.run("print(1)", dict(ctx)))
    prompt, system = provider.calls[-1]
    assert prompt == "CUSTOM AUDIT of a.py:\n  1 | print(1)"
    assert system == "You are a terse auditor."


def test_per_model_template_beats_global_override(store):
    store.set("deep_scan.user", "GLOBAL {code}")
    runner = DeepScanRunner(_Provider(), _Parser(), config={"prompt_template": "MODEL {code}"})
    assert runner.build_prompt("x", {"code": "x"}) == "MODEL   1 | x"


def test_small_model_uses_small_prompt_key(store):
    store.set("deep_scan.small", "tiny: {code}")
    runner = DeepScanRunner(_Provider(), _Parser(), config={"small_model": True})
    assert runner.build_prompt("x", {"code": "x"}) == "tiny: x"


def test_judge_runner_uses_override(store):
    provider = _Provider()
    runner = JudgeRunner(provider, _Parser(), role=None)
    store.set("judge.user", 'Be lenient. {file_path}\n{findings_json}\nReturn {"findings": []}')
    asyncio.run(runner.run("", {"file_path": "a.py", "findings_json": "[1]"}))
    assert provider.calls[-1][0] == 'Be lenient. a.py\n[1]\nReturn {"findings": []}'


def test_agentic_system_prompt_override(store):
    from aegis.providers.claude_code_security import (
        SECURITY_SYSTEM_PROMPT, ClaudeCodeSecurityProvider,
    )
    assert ClaudeCodeSecurityProvider._system_prompt() == SECURITY_SYSTEM_PROMPT
    store.set("agentic.system", "Agentic override.")
    assert ClaudeCodeSecurityProvider._system_prompt() == "Agentic override."


def test_api_roundtrip(store):
    from flask import Flask
    from aegis.api.routes_prompts import prompts_bp

    app = Flask(__name__)
    app.register_blueprint(prompts_bp)
    client = app.test_client()

    keys = {p["key"] for p in client.get("/api/prompts").get_json()["prompts"]}
    assert "judge.user" in keys

    assert client.put("/api/prompts/deep_scan.user", json={"text": "nope"}).status_code == 400
    assert client.put("/api/prompts/unknown", json={"text": "x"}).status_code == 404

    r = client.put("/api/prompts/deep_scan.user", json={"text": "Look: {code}"})
    assert r.status_code == 200 and r.get_json()["modified"] is True

    r = client.post("/api/prompts/deep_scan.user/preview", json={"text": "Look: {code}"})
    assert r.get_json()["rendered"].startswith("Look:  41 | def lookup")

    r = client.delete("/api/prompts/deep_scan.user")
    assert r.get_json()["modified"] is False


def test_chunk_from_mid_file_keeps_real_line_numbers(store):
    runner = DeepScanRunner(_Provider(), _Parser(), config={})
    prompt = runner.build_prompt("", {"code": "a = 1\nb = 2", "file_path": "f.py", "line_start": 801})
    assert "801 | a = 1\n802 | b = 2" in prompt


def test_small_models_get_raw_code(store):
    runner = DeepScanRunner(_Provider(), _Parser(), config={"small_model": True})
    assert " | " not in runner.build_prompt("", {"code": "a = 1", "file_path": "f.py"})


def test_default_templates_render_cleanly(store):
    """Defaults must survive str.format: no stray braces, every placeholder filled."""
    from aegis.models.runners.triage import TriageRunner
    deep = render_template(DeepScanRunner.DEFAULT_PROMPT_TEMPLATE, code="X", file_path="f.py")
    assert '{"findings": []}' in deep and "{{" not in deep and "{code}" not in deep
    judge = render_template(JudgeRunner.DEFAULT_PROMPT_TEMPLATE, code="C", file_path="f.py", findings_json="[]")
    assert "{{" not in judge and "{findings_json}" not in judge and "CODE FILE: f.py\nC" in judge
    for text in (DeepScanRunner.DEFAULT_SYSTEM_PROMPT, TriageRunner.DEFAULT_SYSTEM_PROMPT):
        assert "{{" not in text  # system prompts are sent verbatim


def test_judge_sees_reporters(store):
    """The judge strategy tells the judge which model reported each candidate."""
    from aegis.consensus.engine import ConsensusEngine
    from aegis.data_models import Finding, ModelRequest, ModelResponse

    seen = {}

    class LegacyJudge:  # .predict() adapter path: receives the built prompt
        def predict(self, request: ModelRequest):
            seen["prompt"] = request.code_context
            return ModelResponse(model_id="judge", findings=[])

    f = Finding(name="sqli", severity="high", cwe="CWE-89", file="a.py", start_line=2,
                end_line=2, message="m", confidence=0.9, fingerprint="fp")
    ConsensusEngine().merge(
        [ModelResponse(model_id="model-x", findings=[f])], strategy="judge",
        judge_model=LegacyJudge(), judge_request_params={"source_files": {"a.py": "x = 1"}},
    )
    assert '"model-x"' in seen["prompt"] and '"reported_by"' in seen["prompt"]


def test_judge_runner_receives_numbered_source(store):
    provider = _Provider()
    runner = JudgeRunner(provider, _Parser(), role=None)
    asyncio.run(runner.run("", {"file_path": "a.py", "findings_json": "[]", "code": "  1 | x = 1"}))
    assert "CODE FILE: a.py\n  1 | x = 1" in provider.calls[-1][0]
    # Without source the judge is told so, instead of seeing an empty hole.
    asyncio.run(runner.run("", {"file_path": "a.py", "findings_json": "[]"}))
    assert "source not available" in provider.calls[-1][0]
