import json
import os

import pytest

from agentfit_lite import cli
from agentfit_lite.core import InputError, parse_registry, parse_workflow, load_registry

PAID = cli.PAID
paid_only = pytest.mark.skipif(not PAID, reason="paid edition only")

REG = {"models": [
    {"id": "small", "locality": "local", "context_window": 8000, "tool_calling": True, "json_output": False, "vision": False,
     "cost_in_per_mtok": 1.0, "cost_out_per_mtok": 2.0, "rpm": 100},
    {"id": "big", "locality": "remote", "context_window": 100000, "tool_calling": True, "json_output": True, "vision": True,
     "cost_in_per_mtok": 3.0, "cost_out_per_mtok": 6.0, "rpm": 50},
]}


def w(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
    return str(p)


def run(capsys, *args):
    rc = cli.main(list(args))
    c = capsys.readouterr()
    return rc, c.out, c.err


def findings(out):
    return json.loads(out)["findings"]


def test_missing_permission_exact(tmp_path, capsys):
    r = w(tmp_path, "r.json", REG)
    f = w(tmp_path, "w.json", {"steps": [{"id": "a", "model": "small", "tools": ["x", "y"], "permissions": ["x", "z"]}]})
    _, out, _ = run(capsys, "check", f, "-r", r, "--json")
    fs = {x["code"]: x for x in findings(out)}
    assert fs["missing-permission"]["tools"] == ["y"]
    assert fs["broad-permission"]["tools"] == ["z"]
    f2 = w(tmp_path, "w2.json", {"steps": [{"id": "a", "model": "small", "tools": ["x"], "permissions": ["x"]}]})
    _, out, _ = run(capsys, "check", f2, "-r", r, "--json")
    assert findings(out) == []


def test_handoff_json_from_producer_without_json(tmp_path, capsys):
    r = w(tmp_path, "r.json", REG)
    f = w(tmp_path, "w.json", {"steps": [{"id": "a", "model": "small"}, {"id": "b", "model": "big"}],
                               "edges": [{"from": "a", "to": "b", "format": "json"}]})
    _, out, _ = run(capsys, "check", f, "-r", r, "--json")
    assert [x["code"] for x in findings(out)] == ["handoff-format"]
    f = w(tmp_path, "w3.json", {"steps": [{"id": "a", "model": "big"}, {"id": "b", "model": "big"}],
                                "edges": [{"from": "a", "to": "b", "format": "json"}]})
    _, out, _ = run(capsys, "check", f, "-r", r, "--json")
    assert findings(out) == []


def test_string_edges_and_bad_registry_entries(tmp_path):
    wf = parse_workflow({"steps": [{"id": "a", "model": "small"}, {"id": "b", "model": "big"}], "edges": ["a -> b"]})
    assert wf["edges"][0]["from"] == "a" and wf["edges"][0]["to"] == "b"
    with pytest.raises(InputError):
        parse_registry({"models": ["not a mapping"]})
    with pytest.raises(InputError):
        parse_registry({"models": {"x": 3}})
    reg = parse_registry({"models": {"m1": {"context_window": 1000}}})
    assert reg["m1"]["context_window"] == 1000


def test_registry_limits(tmp_path):
    models = [{"id": "m%d" % i} for i in range(2001)]
    with pytest.raises(InputError):
        parse_registry({"models": models})
    steps = [{"id": "s%d" % i, "model": "m"} for i in range(2001)]
    with pytest.raises(InputError):
        parse_workflow({"steps": steps})
    with pytest.raises(InputError):
        parse_workflow({"steps": [{"id": "a", "model": "m", "tools": ["t%d" % i for i in range(2001)]}]})


def test_numeric_validation_messages():
    with pytest.raises(InputError, match="whole number"):
        parse_workflow({"steps": [{"id": "a", "model": "m", "estimated_input_tokens": 1.5}]})
    with pytest.raises(InputError, match="unreasonably large"):
        parse_workflow({"steps": [{"id": "a", "model": "m", "estimated_input_tokens": 10 ** 16}]})
    with pytest.raises(InputError, match="positive"):
        parse_registry({"models": [{"id": "m", "rpm": 0}]})
    with pytest.raises(InputError, match="zero or positive"):
        parse_registry({"models": [{"id": "m", "cost_in_per_mtok": -0.5}]})
    reg = parse_registry({"models": [{"id": "m", "tool_calling": "yes", "vision": "false"}]})
    assert reg["m"]["tool_calling"] is True and reg["m"]["vision"] is False
    with pytest.raises(InputError):
        parse_registry({"models": [{"id": "m", "locality": "cloud"}]})
    with pytest.raises(InputError):
        parse_workflow({"steps": [{"id": "a", "model": "m", "output_format": "xml"}]})


def test_step_cost_formula():
    from agentfit_lite.analyze import step_cost
    reg = parse_registry(REG)
    c = step_cost(reg["big"], {"input_tokens": 1_000_000, "output_tokens": 500_000})
    assert abs(c - (3.0 + 3.0)) < 1e-12
    assert step_cost({"cost_in": None, "cost_out": None}, {"input_tokens": 5}) is None


def test_shared_rate_uses_model_rpm_when_group_has_no_limit(tmp_path, capsys):
    r = w(tmp_path, "r.json", REG)
    f = w(tmp_path, "w.json", {"steps": [{"id": "a", "model": "big", "projected_rpm": 30, "rate_group": "k"},
                                         {"id": "b", "model": "big", "projected_rpm": 30, "rate_group": "k"}], "edges": []})
    _, out, _ = run(capsys, "check", f, "-r", r, "--json")
    d = json.loads(out)
    assert d["rate_groups"][0]["limit_rpm"] == 50
    assert "shared-rate-limit" in [x["code"] for x in d["findings"]]


def test_output_too_long_and_tpm(tmp_path, capsys):
    r = w(tmp_path, "r.json", {"models": [{"id": "m", "context_window": 100000, "max_output_tokens": 100, "tpm": 1000}]})
    f = w(tmp_path, "w.json", {"steps": [{"id": "a", "model": "m", "estimated_output_tokens": 101},
                                         {"id": "b", "model": "m", "estimated_output_tokens": 100},
                                         {"id": "c", "model": "m", "estimated_input_tokens": 600, "projected_rpm": 2}], "edges": []})
    _, out, _ = run(capsys, "check", f, "-r", r, "--json")
    codes = {(x["step"], x["code"]) for x in findings(out)}
    assert ("a", "output-too-long") in codes and ("b", "output-too-long") not in codes
    assert ("c", "rate-limit") in codes


def test_tools_without_tool_calling(tmp_path, capsys):
    r = w(tmp_path, "r.json", {"models": [{"id": "m", "tool_calling": False}]})
    f = w(tmp_path, "w.json", {"steps": [{"id": "a", "model": "m", "tools": ["t"]}]})
    _, out, _ = run(capsys, "check", f, "-r", r, "--json")
    assert "missing-capability" in [x["code"] for x in findings(out)]


def test_weakest_link_names_worst_step(tmp_path, capsys):
    r = w(tmp_path, "r.json", REG)
    f = w(tmp_path, "w.json", {"steps": [{"id": "a", "model": "small", "requires": ["vision"]},
                                         {"id": "b", "model": "small", "estimated_input_tokens": 9000}], "edges": []})
    _, out, _ = run(capsys, "check", f, "-r", r, "--json")
    wl = json.loads(out)["weakest_link"]
    assert wl["weakest_step"] == "b" and wl["score"] == 100 - 25 - 45


def test_fallback_suggestion_text(tmp_path, capsys):
    r = w(tmp_path, "r.json", REG)
    f = w(tmp_path, "w.json", {"steps": [{"id": "a", "model": "small", "requires": ["vision"], "fallback_models": []}]})
    _, out, _ = run(capsys, "suggest", f, "-r", r)
    assert "add a fallback model" in out
    f = w(tmp_path, "w2.json", {"steps": [{"id": "a", "model": "small", "requires": ["vision"], "fallback_models": ["big"]}]})
    _, out, _ = run(capsys, "suggest", f, "-r", r)
    assert "add a fallback model" not in out


def test_output_file_written_and_text_exit(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = w(tmp_path, "r.json", REG)
    f = w(tmp_path, "w.json", {"steps": [{"id": "a", "model": "small"}]})
    rc, out, _ = run(capsys, "check", f, "-r", r, "-o", "res.txt")
    assert rc == 0 and out == "" and "Fitness score" in (tmp_path / "res.txt").read_text()
    rc, _, err = run(capsys, "matrix", f, "-r", r, "--format", "xml")
    assert rc == 2


def test_version_flags(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0












def test_import_crewai_and_openai(tmp_path, capsys):
    d = tmp_path / "crew"
    (d / "config").mkdir(parents=True)
    (d / "config" / "agents.yaml").write_text("writer:\n  role: w\neditor:\n  role: e\n")
    (d / ".env.example").write_text("OPENAI_MODEL_NAME=gpt-4o\n")
    (d / "crew.py").write_text(
        "class C:\n"
        "    def writer(self):\n        return Agent(config=self.agents_config['writer'], tools=[SearchTool()])\n"
        "    def editor(self):\n        return Agent(config=self.agents_config['editor'])\n"
        "    def t1(self):\n        return Task(config=c, agent=self.writer())\n"
        "    def t2(self):\n        return Task(config=c, agent=self.editor(), context=[self.t1()])\n")
    rc, out, err = run(capsys, "import", "crewai", str(d))
    if rc == 2 and "PyYAML" in err:
        pytest.skip("needs PyYAML")
    doc = json.loads(out)
    assert [s["id"] for s in doc["steps"]] == ["writer", "editor"]
    assert doc["steps"][0]["model"] == "gpt-4o" and doc["steps"][0]["tools"] == ["SearchTool"]
    assert doc["edges"] == [{"from": "writer", "to": "editor", "inferred": False}]
    p = tmp_path / "oa.py"
    p.write_text("a = Agent(name='a')\nb = Agent(name='b', model='gpt-4o-mini')\nt = Agent(name='t', handoffs=[a, b])\n")
    rc, out, _ = run(capsys, "import", "openai-agents", str(p))
    doc = json.loads(out)
    assert {s["id"]: s["model"] for s in doc["steps"]} == {"a": "gpt-4o", "b": "gpt-4o-mini", "t": "gpt-4o"}
    assert len(doc["edges"]) == 2
    rc, _, err = run(capsys, "import", "crewai", str(tmp_path / "missing"))
    assert rc == 2
