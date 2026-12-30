import json
import os

import pytest

from agentfit_lite import cli
from agentfit_lite.core import InputError

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRACE = os.path.join(ROOT, "round3", "trace", "trace.jsonl")
CREW = os.path.join(ROOT, "round2", "repos", "crewAI-examples", "crews", "marketing_strategy")


def w(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text if isinstance(text, str) else json.dumps(text), encoding="utf-8")
    return str(p)


def run(capsys, *args):
    rc = cli.main(list(args))
    c = capsys.readouterr()
    return rc, c.out, c.err


needs_trace = pytest.mark.skipif(not os.path.exists(TRACE), reason="real trace not present")


@needs_trace
def test_observe_flags_truncation_on_real_trace(capsys):
    rc, out, _ = run(capsys, "observe", TRACE, "--json")
    d = json.loads(out)["observed"]
    st = {s["step"]: s for s in d["steps"]}
    assert d["truncated_calls"] == 3
    assert st["writer"]["truncated_calls"] == 2 and st["writer"]["truncation_rate"] == 1.0
    assert st["reviewer"]["truncated_calls"] == 1 and st["researcher"]["truncated_calls"] == 0
    assert st["writer"]["recommended_min_max_tokens"] >= 450
    rc, out, _ = run(capsys, "observe", TRACE, "--fail-on", "truncation")
    assert rc == 1 and "FAIL: 3 truncated" in out


@needs_trace
def test_observe_context_default(capsys):
    rc, out, _ = run(capsys, "observe", TRACE, "--effective-context", "4096", "--declared-context", "32768", "--json")
    rows = json.loads(out)["context_defaults"]
    assert rows and all(r["effective_below_declared"] is True and r["effective_pct_of_declared"] == 12.5 for r in rows)


@needs_trace
def test_ci_fail_on_truncation(capsys, tmp_path):
    from agentfit_lite.core import PAID
    if not PAID:
        pytest.skip("ci is paid")
    wf = w(tmp_path, "wf.json", {"steps": [{"id": "writer", "model": "gpt-4o"}]})
    rc, out, _ = run(capsys, "ci", wf, "--logs", TRACE, "--fail-on", "truncation")
    assert rc == 1 and "3 truncated" in out
    ok = w(tmp_path, "ok.jsonl", json.dumps({"step": "writer", "choices": [{"finish_reason": "stop"}],
                                             "usage": {"prompt_tokens": 5, "completion_tokens": 5}}))
    rc, out, _ = run(capsys, "ci", wf, "--logs", ok, "--fail-on", "truncation")
    assert rc == 0
    rc, _, err = run(capsys, "ci", wf, "--fail-on", "truncation")
    assert rc == 2


def test_observe_anthropic_max_tokens_stop(tmp_path, capsys):
    t = w(tmp_path, "a.jsonl", json.dumps({"step": "s", "type": "message", "stop_reason": "max_tokens",
                                           "usage": {"input_tokens": 10, "output_tokens": 100}}))
    rc, out, _ = run(capsys, "observe", t, "--json")
    assert json.loads(out)["observed"]["steps"][0]["truncated_calls"] == 1


def test_minyaml_matches_pyyaml_on_crewai_files():
    yaml = pytest.importorskip("yaml")
    from agentfit_lite import minyaml
    if not os.path.isdir(CREW):
        pytest.skip("benchmark repo not present")
    n = 0
    for dp, _, fs in os.walk(CREW):
        for f in fs:
            if f in ("agents.yaml", "tasks.yaml"):
                with open(os.path.join(dp, f), encoding="utf-8") as fh:
                    t = fh.read()
                assert minyaml.safe_load(t) == yaml.safe_load(t), f
                n += 1
    assert n >= 2


def test_minyaml_literal_and_lists():
    from agentfit_lite import minyaml
    d = minyaml.safe_load("a:\n  b: |\n    line1\n    line2\n  c: [x, y]\n  n: 3\n  flag: true\nlist:\n  - one\n  - two\n")
    assert d["a"]["b"] == "line1\nline2\n" and d["a"]["c"] == ["x", "y"] and d["a"]["n"] == 3 and d["a"]["flag"] is True
    assert d["list"] == ["one", "two"]
    with pytest.raises(ValueError):
        minyaml.safe_load("a: !!python/object:os.system {}")


def test_crewai_import_without_pyyaml(tmp_path, capsys, monkeypatch):
    import sys
    if not os.path.isdir(CREW):
        pytest.skip("benchmark repo not present")
    rc, with_yaml, _ = run(capsys, "import", "crewai", CREW)
    monkeypatch.setitem(sys.modules, "yaml", None)
    rc2, without, _ = run(capsys, "import", "crewai", CREW)
    assert rc == rc2 == 0
    a, b = json.loads(with_yaml), json.loads(without)
    try:
        import yaml  # noqa
        have = True
    except ImportError:
        have = False
    if have:
        b["import_notes"] = a["import_notes"]
        assert a == b


def test_check_reports_blank_registry_fields_unknown(tmp_path, capsys):
    wf = w(tmp_path, "wf.json", {"steps": [{"id": "a", "model": "qwen2.5:0.5b"}]})
    rc, out, _ = run(capsys, "check", wf)
    assert "unknown (blank in registry" in out and "tool_calling" in out


def test_matrix_unknown_not_ok(tmp_path, capsys):
    wf = w(tmp_path, "wf.json", {"steps": [{"id": "a", "model": "gpt-4o", "requires": ["tool_calling"]}]})
    rc, out, _ = run(capsys, "matrix", wf)
    line = [l for l in out.splitlines() if l.startswith("a ")][0]
    assert "UNKNOWN" in line


# ---- mutation survivors ----

def test_depth_limit_counts_lists():
    from agentfit_lite.core import _depth_ok
    deep = []
    cur = deep
    for _ in range(200):
        nxt = []
        cur.append(nxt)
        cur = nxt
    with pytest.raises(InputError):
        _depth_ok(deep)


def test_langgraph_model_from_chat_constructor(tmp_path, capsys):
    p = tmp_path / "g.py"
    p.write_text("from langchain_ollama import ChatOllama\nllm = ChatOllama(model='local-x')\n"
                 "def agent_a(state):\n    return llm.invoke(state)\n"
                 "g = StateGraph(MessagesState)\ng.add_node('agent_a', agent_a)\n")
    rc, out, _ = run(capsys, "import", "langgraph", str(p), "--no-infer")
    assert rc == 0
    assert all(s["model"] == "local-x" for s in json.loads(out)["steps"])


def test_cost_uses_both_directions():
    from agentfit_lite.analyze import step_cost
    c = step_cost({"cost_in": 2.0, "cost_out": 10.0}, {"input_tokens": 1_000_000, "output_tokens": 1_000_000})
    assert c == pytest.approx(12.0)
    assert step_cost({}, {"input_tokens": 5}) is None


def test_anthropic_refusal_in_content_blocks():
    from agentfit_lite.logs import _classify_record
    rec = {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "I'm sorry, but I can't help with that."}]}
    assert _classify_record(rec) == "refusal"
    ok = {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "Here is the summary."}]}
    assert _classify_record(ok) is None
