import json
import os

import pytest

from agentfit_lite import cli

paid_only = pytest.mark.skipif(not cli.PAID, reason="paid edition only")


def w(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return str(p)














