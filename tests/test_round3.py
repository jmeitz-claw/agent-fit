import json
import os

import pytest

from agentfit_lite import cli


def w(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
    return str(p)


def run(capsys, *args):
    rc = cli.main(list(args))
    c = capsys.readouterr()
    return rc, c.out, c.err


def test_observe_openai_jsonl(tmp_path, capsys):
    lines = [
        {"step": "researcher", "model": "gpt-4o", "usage": {"prompt_tokens": 1000, "completion_tokens": 200}},
        {"step": "researcher", "model": "gpt-4o", "usage": {"prompt_tokens": 3000, "completion_tokens": 100}},
        {"step": "writer", "model": "gpt-4o", "usage": {"input_tokens": 500, "output_tokens": 50}},
        {"step": "writer", "model": "gpt-4o", "status": 429},
        {"step": "writer", "model": "gpt-4o", "stop_reason": "refusal"},
    ]
    t = w(tmp_path, "t.jsonl", "\n".join(json.dumps(x) for x in lines))
    rc, out, err = run(capsys, "observe", t, "--json")
    assert rc == 0, err
    st = {s["step"]: s for s in json.loads(out)["observed"]["steps"]}
    assert st["researcher"]["max_prompt_tokens"] == 3000 and st["researcher"]["peak_context_tokens"] == 3100
    assert st["writer"]["rate_limit_events"] == 1 and st["writer"]["refusals"] == 1


def test_observe_cassette_and_headroom(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cas = w(tmp_path, "c.json", {"schema": "trace-replay.cassette", "calls": [
        {"step": "a", "model": "m", "usage": {"prompt_tokens": 6000, "completion_tokens": 500}}]})
    r = w(tmp_path, "r.json", {"models": [{"id": "m", "context_window": 10000}]})
    wf = w(tmp_path, "wf.json", {"steps": [{"id": "a", "model": "m"}, {"id": "b", "model": "m"}]})
    rc, out, err = run(capsys, "observe", cas, "-w", wf, "-r", r, "--json", "--growth", "2")
    assert rc == 0, err
    rows = {x["step"]: x for x in json.loads(out)["headroom"]["steps"]}
    assert rows["a"]["headroom_pct"] == 35.0 and rows["a"]["projected_overflow_at_growth"] is True
    rc, out, _ = run(capsys, "observe", cas, "-w", wf, "-r", r, "--write-workflow", "filled.json")
    filled = json.loads((tmp_path / "filled.json").read_text())
    a = [s for s in filled["steps"] if s["id"] == "a"][0]
    assert a["estimated_input_tokens"] == 6000
    rc, out, _ = run(capsys, "check", "filled.json", "-r", r, "--json")
    assert rc == 0


def test_observe_bad_input(tmp_path, capsys):
    rc, _, err = run(capsys, "observe", str(tmp_path / "missing.jsonl"))
    assert rc == 2 and "Traceback" not in err
    t = w(tmp_path, "t.jsonl", "{}\n")
    rc, _, err = run(capsys, "observe", t, "--growth", "-1")
    assert rc == 2


def test_import_inference_crewai(tmp_path, capsys):
    d = tmp_path / "crew"
    (d / "config").mkdir(parents=True)
    (d / "config" / "agents.yaml").write_text("writer:\n  role: Writer\n  goal: Write clear release notes for users\n  backstory: Experienced writer\n")
    (d / "config" / "tasks.yaml").write_text("write_task:\n  description: Write the notes from the changelog and list every change\n  expected_output: Markdown notes\n")
    (d / "crew.py").write_text(
        "class C:\n"
        "    def writer(self):\n        return Agent(config=self.agents_config['writer'], tools=[SearchTool()])\n"
        "    def write_task(self):\n        return Task(config=self.tasks_config['write_task'], agent=self.writer(), output_json=Notes)\n")
    rc, out, err = run(capsys, "import", "crewai", str(d))
    if rc == 2 and "PyYAML" in err:
        pytest.skip("needs PyYAML")
    if any("PyYAML not installed" in n for n in json.loads(out).get("import_notes", [])):
        pytest.skip("needs PyYAML")
    s = json.loads(out)["steps"][0]
    assert s["estimated_input_tokens"] > 300
    assert "tool_calling" in s["requires"]
    assert any("agents.yaml" in x for x in s["inference"]["sources"])
    assert s["max_iter"] == 20


def test_import_inference_openai_agents(tmp_path, capsys):
    p = tmp_path / "oa.py"
    p.write_text("a = Agent(name='a', instructions='Translate to Spanish carefully', output_type=Out)\n"
                 "o = Agent(name='o', instructions='Coordinate', tools=[a.as_tool(tool_name='t', tool_description='d')])\n")
    rc, out, _ = run(capsys, "import", "openai-agents", str(p))
    d = json.loads(out)
    steps = {s["id"]: s for s in d["steps"]}
    assert steps["a"]["requires"] == ["json_output"]
    assert "tool_calling" in steps["o"]["requires"]
    assert {"from": "o", "to": "a", "inferred": False, "kind": "agent-as-tool"} in d["edges"]
    assert any("oa.py:" in x for x in steps["a"]["inference"]["sources"])
    rc, out, _ = run(capsys, "import", "openai-agents", str(p), "--no-infer")
    assert "estimated_input_tokens" not in json.loads(out)["steps"][0]


def test_starter_registry_has_sources():
    from agentfit_lite.core import load_doc
    import agentfit_lite.examples as ex
    d = json.loads(ex.STARTER_REGISTRY_JSON)
    ids = {m["id"] for m in d["models"]}
    assert "gpt-4o" in ids and "claude-sonnet-5-6" in ids
    for m in d["models"]:
        if m["id"] != "qwen2.5:0.5b":
            assert m["sources"][0]["url"].startswith("https://") and m["sources"][0]["retrieved"] == "2026-12-30"
