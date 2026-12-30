import json
import os
import subprocess
import sys

from agentfit_lite import cli

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def w(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
    return str(p)


def run(capsys, *args):
    rc = cli.main(list(args))
    c = capsys.readouterr()
    return rc, c.out, c.err


def test_check_prints_inferred_profile(tmp_path, capsys):
    wf = w(tmp_path, "wf.json", {"steps": [{"id": "a", "model": "m", "estimated_input_tokens": 1000,
                                            "inference": {"sources": ["x.py:3 (instructions, ~700 tok)"]}, "max_iter": 20}],
                                 "loop_limits": [{"recursion_limit": 50, "source": "x.ipynb:9"}]})
    r = w(tmp_path, "r.json", {"models": [{"id": "m", "context_window": 4000}]})
    rc, out, _ = run(capsys, "check", wf, "-r", r)
    assert rc == 0
    assert "Inferred profile" in out and "75.0%" in out and "x.py:3" in out
    assert "max_iter 20" in out and "recursion_limit 50" in out




def test_observe_loopledger_and_anthropic(tmp_path, capsys):
    led = w(tmp_path, "l.json", {"entries": [
        {"agent": "planner", "model": "m", "usage": {"input_tokens": 200, "output_tokens": 20}},
        {"agent": "planner", "model": "m", "error": {"type": "rate_limit_error"}, "status": 429}]})
    rc, out, err = run(capsys, "observe", led, "--json")
    assert rc == 0, err
    st = json.loads(out)["observed"]["steps"][0]
    assert st["step"] == "planner" and st["max_prompt_tokens"] == 200 and st["rate_limit_events"] == 1


def test_observe_growth_validation(tmp_path, capsys):
    t = w(tmp_path, "t.jsonl", json.dumps({"step": "a", "usage": {"prompt_tokens": 1}}))
    rc, _, err = run(capsys, "observe", t, "--growth", "nan")
    assert rc == 2 and "Traceback" not in err


def test_lite_readme_strips_paid_sections():
    bl = os.path.join(ROOT, "build_lite.py")
    if not os.path.exists(bl):
        import pytest
        pytest.skip("not in source tree")
    sys.path.insert(0, ROOT)
    import build_lite
    src = "# T\n\n## Keep\n\na\n\n## Paid commands\n\nsecret\n\n### Sub\n\nx\n\n## Solver (paid)\n\ny\n\n## After\n\nz\n"
    out = build_lite.strip_paid_sections(src)
    assert "secret" not in out and "Sub" not in out and "\ny\n" not in out
    assert "## Keep" in out and "## After" in out and "z" in out
