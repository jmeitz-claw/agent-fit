import io
import json
import os
import random
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agentfit_lite import cli

PAID = cli.PAID
paid_only = pytest.mark.skipif(not PAID, reason="paid edition only")


def run(capsys, *args):
    rc = cli.main(list(args))
    c = capsys.readouterr()
    return rc, c.out, c.err


# ---------------- packaging ----------------



def test_paid_license_matches_metadata():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "LICENSE"), encoding="utf-8") as fh:
        lic = fh.read()
    if PAID:
        assert "proprietary" in lic.lower() and "MIT License" not in lic
    else:
        assert "MIT License" in lic


# ---------------- solver ----------------

def _rand_instance(rng):
    nm = rng.randint(1, 6)
    models = []
    for i in range(nm):
        models.append({"id": "m%d" % i, "locality": rng.choice(["local", "remote"]),
                       "context_window": rng.choice([4000, 8000, 32000, 128000]),
                       "tool_calling": rng.choice([True, True, False]), "vision": rng.choice([True, False]),
                       "json_output": True, "rpm": rng.choice([20, 50, 100]), "tpm": rng.choice([50000, 200000]),
                       "cost_in_per_mtok": rng.choice([0, 0.5, 1, 3]), "cost_out_per_mtok": rng.choice([0, 1, 4])})
    steps = []
    for j in range(rng.randint(1, 7)):
        s = {"id": "s%d" % j, "model": "m0", "estimated_input_tokens": rng.choice([500, 3000, 7000, 20000]),
             "projected_rpm": rng.choice([5, 15, 30]), "rate_group": rng.choice(["k", "k", None])}
        if rng.random() < 0.3:
            s["requires"] = ["vision"]
        if rng.random() < 0.3:
            s["tools"] = ["t"]
        steps.append(s)
    return {"models": models}, {"steps": steps, "edges": [], "rate_groups": {"k": {"rpm": rng.choice([30, 60]), "tpm": rng.choice([100000, 1000000])}}}


def _cost_and_feasible(assign_rows, wf, reg, lock=None):
    from agentfit_lite.analyze import candidates, step_cost
    steps = {s["id"]: s for s in wf["steps"]}
    total = 0.0
    groups_rpm, groups_tpm = {}, {}
    for r in assign_rows:
        s = steps[r["step"]]
        m = r["suggested"]
        if m is None:
            return None
        c = [x for x in candidates(s, reg, lock) if x["model"] == m]
        if not c:
            return None
        total += step_cost(reg[m], s) or 0.0
        g = s["rate_group"]
        if g and reg[m].get("locality") != "local" and s["rpm"]:
            groups_rpm[g] = groups_rpm.get(g, 0) + s["rpm"]
            groups_tpm[g] = groups_tpm.get(g, 0) + s["rpm"] * ((s["input_tokens"] or 0) + (s["output_tokens"] or 0))
    for g in groups_rpm:
        lim = wf["rate_groups"].get(g, {})
        if lim.get("rpm") and groups_rpm[g] > lim["rpm"]:
            return "infeasible"
        if lim.get("tpm") and groups_tpm[g] > lim["tpm"]:
            return "infeasible"
    return total








# ---------------- refusals ----------------



# ---------------- probe robustness ----------------



def _serve(mode):
    _Flaky.mode = mode
    _Flaky.hits["n"] = 0
    srv = HTTPServer(("127.0.0.1", 0), _Flaky)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv




