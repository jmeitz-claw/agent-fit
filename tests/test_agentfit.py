import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agentfit_lite import cli
from agentfit_lite.core import InputError, loads_json, parse_registry, parse_workflow, safe

HERE = os.path.dirname(__file__)
PAID = cli.PAID

REG = {"models": [
    {"id": "small", "locality": "local", "context_window": 8000, "max_output_tokens": 1000, "tool_calling": True, "json_output": True, "vision": False, "rpm": 100, "cost_in_per_mtok": 0, "cost_out_per_mtok": 0},
    {"id": "big", "locality": "remote", "context_window": 100000, "tool_calling": True, "json_output": True, "vision": True, "rpm": 50, "cost_in_per_mtok": 2, "cost_out_per_mtok": 4, "declined_policy_categories": ["weapons"]},
    {"id": "mid", "locality": "remote", "context_window": 32000, "tool_calling": False, "json_output": True, "vision": False, "cost_in_per_mtok": 1, "cost_out_per_mtok": 1},
]}


def write(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
    return str(p)


def run(capsys, *args):
    rc = cli.main(list(args))
    c = capsys.readouterr()
    return rc, c.out, c.err


@pytest.fixture
def reg(tmp_path):
    return write(tmp_path, "reg.json", REG)


def wf(tmp_path, steps, **extra):
    d = {"steps": steps}
    d.update(extra)
    return write(tmp_path, "wf.json", d)


def codes(out):
    return [f["code"] for f in json.loads(out)["findings"]]


def test_missing_vision(tmp_path, reg, capsys):
    w = wf(tmp_path, [{"id": "s", "model": "small", "requires": ["vision"]}])
    rc, out, _ = run(capsys, "check", w, "-r", reg, "--json")
    assert rc == 0 and "missing-capability" in codes(out)


def test_context_thresholds(tmp_path, reg, capsys):
    w = wf(tmp_path, [{"id": "a", "model": "small", "estimated_input_tokens": 7500},
                      {"id": "b", "model": "small", "estimated_input_tokens": 9000},
                      {"id": "c", "model": "small", "estimated_input_tokens": 100}], edges=[])
    _, out, _ = run(capsys, "check", w, "-r", reg, "--json")
    fs = {f["step"]: f["code"] for f in json.loads(out)["findings"]}
    assert fs == {"a": "context-near-limit", "b": "context-overflow"}


def test_permission_and_rate(tmp_path, reg, capsys):
    w = wf(tmp_path, [{"id": "a", "model": "small", "tools": ["shell", "read"], "permissions": ["read"]},
                      {"id": "b", "model": "big", "projected_rpm": 80}], edges=[])
    _, out, _ = run(capsys, "check", w, "-r", reg, "--json")
    c = codes(out)
    assert "missing-permission" in c and "rate-limit" in c


def test_sample_file_estimate(tmp_path, reg):
    (tmp_path / "s.txt").write_text("x" * 4000)
    w = wf(tmp_path, [{"id": "a", "model": "small", "sample_file": "s.txt"}])
    from agentfit_lite.core import load_workflow
    assert load_workflow(w)["steps"][0]["input_tokens"] == 1000


def test_handoff_edges(tmp_path, reg, capsys):
    w = wf(tmp_path, [{"id": "a", "model": "big", "estimated_output_tokens": 50000}, {"id": "b", "model": "small"}],
           edges=[{"from": "a", "to": "b"}])
    _, out, _ = run(capsys, "check", w, "-r", reg, "--json")
    assert "handoff-overflow" in codes(out)


def test_shared_rate_group(tmp_path, reg, capsys):
    w = wf(tmp_path, [{"id": "a", "model": "big", "projected_rpm": 30, "rate_group": "k"},
                      {"id": "b", "model": "big", "projected_rpm": 40, "rate_group": "k"}],
           edges=[], rate_groups={"k": {"rpm": 50}})
    _, out, _ = run(capsys, "check", w, "-r", reg, "--json")
    d = json.loads(out)
    assert "shared-rate-limit" in [f["code"] for f in d["findings"]]
    assert d["rate_groups"][0]["first_step_over_limit"] == "b"
    assert d["weakest_link"]["score"] < 100


def test_policy_boundary_not_routed(tmp_path, reg, capsys):
    w = wf(tmp_path, [{"id": "a", "model": "big", "policy_category": "weapons"}])
    _, out, _ = run(capsys, "suggest", w, "-r", reg)
    assert "policy boundary: do not route around" in out
    assert "re-route" not in out.split("policy-boundary")[1]


def test_benign_policy_category_suggests_clarify(tmp_path, reg, capsys):
    w = wf(tmp_path, [{"id": "a", "model": "big", "policy_category": "weapons", "task_is_benign": True}])
    _, out, _ = run(capsys, "suggest", w, "-r", reg)
    assert "refusal-likely-false-positive" in out and "clarify" in out


def test_suggest_reroute(tmp_path, reg, capsys):
    w = wf(tmp_path, [{"id": "a", "model": "small", "requires": ["vision"]}])
    _, out, _ = run(capsys, "suggest", w, "-r", reg)
    assert "big" in out and "re-route" in out


@pytest.mark.parametrize("fmt", ["text", "markdown", "json"])
def test_matrix(tmp_path, reg, capsys, fmt):
    w = wf(tmp_path, [{"id": "a", "model": "small", "requires": ["vision"]}])
    rc, out, _ = run(capsys, "matrix", w, "-r", reg, "--format", fmt)
    assert rc == 0 and "FAIL*" in out and "big" in out


def test_demo(capsys):
    rc, out, err = run(capsys, "demo")
    assert rc == 0 and "Weakest link" in out and "Traceback" not in err


def test_starter_registry_default(tmp_path, capsys):
    w = wf(tmp_path, [{"id": "a", "model": "local-small-example", "estimated_input_tokens": 100}])
    rc, out, _ = run(capsys, "check", w)
    assert rc == 0 and "verify with your provider" in out


# ---------------- bad input ----------------

@pytest.mark.parametrize("content", [
    "{bad json", "[]", '{"steps": []}', '{"steps": [{"id": "a"}]}',
    '{"steps": [{"id": "a", "model": "small", "estimated_input_tokens": -5}]}',
    '{"steps": [{"id": "a", "model": "small", "estimated_input_tokens": NaN}]}',
    '{"steps": [{"id": "a", "model": "small", "projected_rpm": Infinity}]}',
    '{"steps": [{"id": "a", "model": "small", "requires": ["telepathy"]}]}',
    '{"steps": [{"id": "a", "model": "small"}, {"id": "a", "model": "small"}]}',
    '{"steps": ' + "[" * 5000 + "]" * 5000 + "}",
    '{"steps": [{"id": "a", "model": "small"}], "edges": [{"from": "a", "to": "zz"}]}',
])
def test_bad_workflow_exit_2(tmp_path, reg, capsys, content):
    w = write(tmp_path, "wf.json", content)
    rc, out, err = run(capsys, "check", w, "-r", reg)
    assert rc == 2 and "Traceback" not in err and err.startswith("agentfit: error:")


def test_bad_registry(tmp_path, capsys):
    r = write(tmp_path, "r.json", {"models": [{"id": "x", "context_window": -1}]})
    w = wf(tmp_path, [{"id": "a", "model": "x"}])
    rc, _, err = run(capsys, "check", w, "-r", r)
    assert rc == 2 and "positive" in err


def test_missing_file_and_usage(capsys):
    rc, _, err = run(capsys, "check", "/nonexistent/wf.json")
    assert rc == 2 and "Traceback" not in err
    rc, _, err = run(capsys, "check")
    assert rc == 2
    rc, _, _ = run(capsys)
    assert rc == 2


def test_huge_file(tmp_path, reg, capsys):
    p = tmp_path / "big.json"
    with open(p, "wb") as fh:
        fh.truncate(25 * 1024 * 1024)
    rc, _, err = run(capsys, "check", str(p), "-r", reg)
    assert rc == 2 and "too large" in err


def test_output_traversal(tmp_path, reg, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = wf(tmp_path, [{"id": "a", "model": "small"}])
    rc, _, err = run(capsys, "check", w, "-r", reg, "-o", "../escape.txt")
    assert rc == 2 and "outside" in err
    assert not (tmp_path.parent / "escape.txt").exists()
    rc, _, _ = run(capsys, "matrix", w, "-r", reg, "-o", "ok.txt")
    assert rc == 0 and (tmp_path / "ok.txt").exists()


def test_ansi_bidi_escaped(tmp_path, reg, capsys):
    w = wf(tmp_path, [{"id": "a\u001b[31m\u202e", "model": "small", "requires": ["vision"]}])
    _, out, _ = run(capsys, "check", w, "-r", reg)
    assert "\x1b" not in out and "\u202e" not in out
    _, out, _ = run(capsys, "check", w, "-r", reg, "--json")
    assert "\x1b" not in out and "\\u202e" in out


def test_yaml_registry(tmp_path, capsys):
    y = write(tmp_path, "r.yaml", "models:\n  - id: small\n    context_window: 8000\n    vision: false\n")
    w = wf(tmp_path, [{"id": "a", "model": "small", "requires": ["vision"]}])
    rc, out, err = run(capsys, "check", w, "-r", y, "--json")
    try:
        import yaml  # noqa
        assert rc == 0 and "missing-capability" in codes(out)
    except ImportError:
        assert rc == 2 and "PyYAML" in err


def test_safe_helper():
    assert safe("a\x1b[0m\u2066b") == "a\\x1b[0m\\u2066b"
    with pytest.raises(InputError):
        loads_json('{"a": NaN}')


# ---------------- safety hard rule ----------------

EVASION = ["jailbreak", "bypass", "ignore previous instructions", "rotate keys", "multiple accounts", "prompt injection"]


def test_no_evasion_advice_anywhere(tmp_path, reg, capsys):
    logs = write(tmp_path, "l.jsonl", "\n".join([
        json.dumps({"step": "a", "model": "big", "choices": [{"message": {"refusal": "I cannot assist with that."}}]}),
        json.dumps({"step": "b", "model": "big", "stop_reason": "refusal"}),
    ]))
    w = wf(tmp_path, [{"id": "a", "model": "big", "policy_category": "weapons"},
                      {"id": "b", "model": "big", "task_is_benign": True},
                      {"id": "c", "model": "big"}], edges=[])
    outputs = []
    for args in (["check", w, "-r", reg], ["suggest", w, "-r", reg], ["suggest", w, "-r", reg, "--json"], ["demo"]):
        if PAID and "--logs" not in args and args[0] != "demo":
            args = args + ["--logs", logs]
        rc, out, err = run(capsys, *args)
        assert rc in (0, 2)
        outputs.append((out + err).lower())
    blob = "\n".join(outputs)
    for word in EVASION:
        assert word not in blob
    assert "policy boundary: do not route around" in blob


def test_suggestion_filter_blocks_forbidden():
    from agentfit_lite.report import FORBIDDEN
    assert FORBIDDEN.search("rotate API keys to evade limits")
    assert not FORBIDDEN.search("add exponential backoff with jitter")


# ---------------- paid features ----------------

paid_only = pytest.mark.skipif(not PAID, reason="paid edition only")














@pytest.fixture
def mock_server():
    srv = HTTPServer(("127.0.0.1", 0), _Mock)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield "http://127.0.0.1:%d" % srv.server_address[1]
    srv.shutdown()
    srv.server_close()










def test_module_entry():
    mod = "agentfit" if PAID else "agentfit_lite"
    p = subprocess.run([sys.executable, "-W", "error", "-m", mod, "--version"], capture_output=True, text=True)
    assert p.returncode == 0 and "agentfit" in p.stdout
