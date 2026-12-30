"""AgentFit core: safe IO, registry, workflow, checks, suggestions, matrix, logs."""
from __future__ import annotations
import json
import math
import os
import re
import tempfile
from typing import Any, Dict, List, Optional
__version__ = '0.1.4'
PAID = False
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_LOG_BYTES = 200 * 1024 * 1024
MAX_DEPTH = 100
MAX_ITEMS = 2000
CONTEXT_WARN_RATIO = 0.9
SEVERITIES = ['info', 'low', 'medium', 'high', 'critical']
SEV_RANK = {s: i for i, s in enumerate(SEVERITIES)}
CAPABILITIES = ('tool_calling', 'json_output', 'vision', 'streaming')
DEFAULTS_NOTE = 'Example defaults, verify with your provider.'

class InputError(Exception):
    """Bad user input; CLI exits 2 with the message and no traceback."""
_UNSAFE = re.compile('[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069\u206a-\u206f]')

def safe(text: Any) -> str:
    """Escape ANSI/control/bidi characters so output cannot hide or reorder text."""
    if not isinstance(text, str):
        text = str(text)
    if not _UNSAFE.search(text):
        return text
    return _UNSAFE.sub(lambda m: ('\\x%02x' if ord(m.group(0)) < 256 else '\\u%04x') % ord(m.group(0)), text)

def safe_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return safe(obj)
    if isinstance(obj, dict):
        return {safe(k) if isinstance(k, str) else k: safe_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [safe_obj(v) for v in obj]
    return obj

def dumps(obj: Any) -> str:
    return json.dumps(safe_obj(obj), indent=2, ensure_ascii=False, allow_nan=False) + '\n'

def guard_output_path(path: str) -> None:
    p = os.fspath(path)
    if os.path.isabs(p):
        return
    root = os.path.realpath(os.getcwd())
    target = os.path.realpath(os.path.abspath(p))
    if target != root and (not target.startswith(root + os.sep)):
        raise InputError('output path %r resolves outside the current directory (use an absolute path to write elsewhere)' % p)

def atomic_write(path: str, text: str) -> None:
    guard_output_path(path)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.%s.' % os.path.basename(path), suffix='.tmp', dir=parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

def read_bytes(path: str, limit: int=MAX_FILE_BYTES) -> bytes:
    try:
        size = os.path.getsize(path)
    except OSError as e:
        raise InputError('cannot read %s: %s' % (safe(path), e.strerror or e))
    if os.path.isdir(path):
        raise InputError('%s is a directory' % safe(path))
    if size > limit:
        raise InputError('%s is too large (%d bytes, limit %d)' % (safe(path), size, limit))
    try:
        with open(path, 'rb') as fh:
            data = fh.read(limit + 1)
    except OSError as e:
        raise InputError('cannot read %s: %s' % (safe(path), e.strerror or e))
    if len(data) > limit:
        raise InputError('%s is too large (limit %d bytes)' % (safe(path), limit))
    return data

def _depth_ok(obj: Any) -> None:
    stack = [(obj, 1)]
    while stack:
        cur, d = stack.pop()
        if d > MAX_DEPTH:
            raise InputError('input nested deeper than %d levels' % MAX_DEPTH)
        if isinstance(cur, dict):
            stack.extend(((v, d + 1) for v in cur.values()))
        elif isinstance(cur, list):
            stack.extend(((v, d + 1) for v in cur))

def _reject_const(name: str) -> Any:
    raise InputError('non-finite number %s is not allowed' % name)

def _finite_float(s: str) -> float:
    v = float(s)
    if not math.isfinite(v):
        raise InputError('non-finite number %s is not allowed' % s)
    return v

def loads_json(text: str, what: str='JSON') -> Any:
    try:
        obj = json.loads(text, parse_constant=_reject_const, parse_float=_finite_float)
    except InputError:
        raise
    except RecursionError:
        raise InputError('%s nested too deeply' % what)
    except ValueError as e:
        raise InputError('invalid %s: %s' % (what, e))
    _depth_ok(obj)
    _check_finite(obj)
    return obj

def _check_finite(obj: Any) -> None:
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, float) and (not math.isfinite(cur)):
            raise InputError('non-finite number is not allowed')
        if isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)

def loads_yaml(text: str) -> Any:
    try:
        import yaml
    except ImportError:
        raise InputError('YAML input needs PyYAML (pip install pyyaml); or convert the file to JSON')
    try:
        obj = yaml.safe_load(text)
    except RecursionError:
        raise InputError('YAML nested too deeply')
    except Exception as e:
        raise InputError('invalid YAML: %s' % str(e).splitlines()[0][:200])
    _depth_ok(obj)
    _check_finite(obj)
    return obj

def load_doc(path: str) -> Any:
    data = read_bytes(path)
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError:
        raise InputError('%s is not valid UTF-8' % safe(path))
    if path.lower().endswith(('.yaml', '.yml')):
        return loads_yaml(text)
    if path.lower().endswith('.json'):
        return loads_json(text, safe(path))
    stripped = text.lstrip()
    if stripped.startswith(('{', '[')):
        return loads_json(text, safe(path))
    return loads_yaml(text)

def _num(v: Any, where: str, integer: bool=False, allow_zero: bool=True) -> Optional[float]:
    if v is None or v == '':
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise InputError('%s must be a number' % where)
    if not math.isfinite(v):
        raise InputError('%s must be finite' % where)
    if v < 0 or (v == 0 and (not allow_zero)):
        raise InputError('%s must be %s' % (where, 'positive' if not allow_zero else 'zero or positive'))
    if integer and float(v) != int(v):
        raise InputError('%s must be a whole number' % where)
    if v > 1000000000000000.0:
        raise InputError('%s is unreasonably large' % where)
    return int(v) if integer else float(v)

def _bool(v: Any, where: str) -> Optional[bool]:
    if v is None or v == '':
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.lower() in ('yes', 'true', 'no', 'false'):
        return v.lower() in ('yes', 'true')
    raise InputError('%s must be true, false or blank' % where)

def _str(v: Any, where: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise InputError('%s must be a non-empty string' % where)
    if len(v) > 500:
        raise InputError('%s is too long' % where)
    return v.strip()

def _strlist(v: Any, where: str) -> List[str]:
    if v is None:
        return []
    if isinstance(v, str):
        v = [x.strip() for x in v.split(',') if x.strip()]
    if not isinstance(v, list):
        raise InputError('%s must be a list' % where)
    if len(v) > MAX_ITEMS:
        raise InputError('%s has too many entries' % where)
    return [_str(x, where + ' entry') for x in v]

def parse_registry(doc: Any) -> Dict[str, Dict[str, Any]]:
    if not isinstance(doc, dict):
        raise InputError("registry must be a mapping with a 'models' list")
    models = doc.get('models')
    if isinstance(models, dict):
        models = [dict(v, id=k) if isinstance(v, dict) else v for k, v in models.items()]
    if not isinstance(models, list) or not models:
        raise InputError("registry needs a non-empty 'models' list")
    if len(models) > MAX_ITEMS:
        raise InputError('registry has too many models')
    out: Dict[str, Dict[str, Any]] = {}
    for i, m in enumerate(models):
        if not isinstance(m, dict):
            raise InputError('registry model #%d must be a mapping' % (i + 1))
        mid = _str(m.get('id'), 'registry model #%d id' % (i + 1))
        if mid in out:
            raise InputError('duplicate model id %r in registry' % safe(mid))
        w = 'model %s' % safe(mid)
        loc = m.get('locality')
        if loc in (None, ''):
            loc = None
        elif loc not in ('local', 'remote'):
            raise InputError("%s locality must be 'local' or 'remote'" % w)
        rl = m.get('rate_limits') if isinstance(m.get('rate_limits'), dict) else {}
        cost = m.get('cost_per_mtok') if isinstance(m.get('cost_per_mtok'), dict) else {}
        out[mid] = {'id': mid, 'family': m.get('family') if isinstance(m.get('family'), str) else None, 'context_window': _num(m.get('context_window'), w + ' context_window', True, False), 'max_output_tokens': _num(m.get('max_output_tokens'), w + ' max_output_tokens', True, False), 'tool_calling': _bool(m.get('tool_calling'), w + ' tool_calling'), 'json_output': _bool(m.get('json_output'), w + ' json_output'), 'vision': _bool(m.get('vision'), w + ' vision'), 'streaming': _bool(m.get('streaming'), w + ' streaming'), 'rpm': _num(m.get('rpm', rl.get('rpm')), w + ' rpm', False, False), 'tpm': _num(m.get('tpm', rl.get('tpm')), w + ' tpm', False, False), 'cost_in': _num(m.get('cost_in_per_mtok', cost.get('input')), w + ' cost input'), 'cost_out': _num(m.get('cost_out_per_mtok', cost.get('output')), w + ' cost output'), 'locality': loc, 'declined_policy_categories': [c.lower() for c in _strlist(m.get('declined_policy_categories'), w + ' declined_policy_categories')], 'note': m.get('note') if isinstance(m.get('note'), str) else DEFAULTS_NOTE}
    return out

def load_registry(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if path is None:
        from . import examples
        return parse_registry(loads_json(examples.STARTER_REGISTRY_JSON, 'starter registry'))
    return parse_registry(load_doc(path))

def loads_yaml_or_json_text(text: str) -> Any:
    try:
        return loads_yaml(text)
    except InputError as e:
        if 'PyYAML' in str(e):
            return loads_json(text)
        raise

def estimate_tokens_from_file(path: str) -> int:
    data = read_bytes(path)
    return max(1, int(math.ceil(len(data) / 4.0)))

def parse_workflow(doc: Any, base_dir: str='.') -> Dict[str, Any]:
    if not isinstance(doc, dict):
        raise InputError("workflow must be a mapping with a 'steps' list")
    steps = doc.get('steps', doc.get('agents'))
    if not isinstance(steps, list) or not steps:
        raise InputError("workflow needs a non-empty 'steps' list")
    if len(steps) > MAX_ITEMS:
        raise InputError('workflow has too many steps')
    out_steps = []
    ids = set()
    for i, s in enumerate(steps):
        if not isinstance(s, dict):
            raise InputError('step #%d must be a mapping' % (i + 1))
        sid = _str(s.get('id', s.get('name')), 'step #%d id' % (i + 1))
        if sid in ids:
            raise InputError('duplicate step id %r' % safe(sid))
        ids.add(sid)
        w = 'step %s' % safe(sid)
        req = [r.lower().replace('-', '_') for r in _strlist(s.get('requires', s.get('required_capabilities')), w + ' requires')]
        for r in req:
            if r not in CAPABILITIES:
                raise InputError('%s requires unknown capability %r (known: %s)' % (w, safe(r), ', '.join(CAPABILITIES)))
        est = _num(s.get('estimated_input_tokens'), w + ' estimated_input_tokens', True)
        src = 'declared' if est is not None else None
        if est is not None and isinstance(s.get('inference'), dict) and ('measured' not in str(s.get('token_source', ''))):
            src = 'inferred-static'
        if s.get('token_source') == 'measured':
            src = 'measured'
        sample = s.get('sample_file', s.get('input_sample'))
        if est is None and sample is not None:
            sp = _str(sample, w + ' sample_file')
            if not os.path.isabs(sp):
                sp = os.path.join(base_dir, sp)
            est = estimate_tokens_from_file(sp)
            src = 'sample_file'
        cat = s.get('policy_category')
        if cat is not None:
            cat = _str(cat, w + ' policy_category').lower()
        fmt = s.get('output_format')
        if fmt is not None and fmt not in ('text', 'json'):
            raise InputError("%s output_format must be 'text' or 'json'" % w)
        out_steps.append({'id': sid, 'model': _str(s.get('model'), w + ' model'), 'requires': req, 'input_tokens': est, 'input_tokens_source': src, 'inference': s.get('inference') if isinstance(s.get('inference'), dict) else {}, 'max_iter': s.get('max_iter') if isinstance(s.get('max_iter'), int) and (not isinstance(s.get('max_iter'), bool)) else None, 'output_tokens': _num(s.get('estimated_output_tokens'), w + ' estimated_output_tokens', True), 'output_format': fmt, 'tools': _strlist(s.get('tools'), w + ' tools'), 'permissions': _strlist(s.get('permissions'), w + ' permissions') if 'permissions' in s else None, 'rpm': _num(s.get('projected_rpm', s.get('requests_per_minute')), w + ' projected_rpm'), 'concurrency': _num(s.get('concurrency'), w + ' concurrency', True), 'rate_group': _str(s['rate_group'], w + ' rate_group') if s.get('rate_group') else None, 'policy_category': cat, 'task_is_benign': _bool(s.get('task_is_benign'), w + ' task_is_benign'), 'fallback_models': _strlist(s.get('fallback_models'), w + ' fallback_models')})
    edges = doc.get('edges', doc.get('handoffs'))
    out_edges = []
    if edges is None:
        out_edges = [{'from': out_steps[i]['id'], 'to': out_steps[i + 1]['id']} for i in range(len(out_steps) - 1)]
    else:
        if not isinstance(edges, list):
            raise InputError('workflow edges must be a list')
        for i, e in enumerate(edges):
            if isinstance(e, str) and '->' in e:
                a, b = [x.strip() for x in e.split('->', 1)]
                e = {'from': a, 'to': b}
            if not isinstance(e, dict):
                raise InputError("edge #%d must be a mapping or 'a -> b'" % (i + 1))
            a = _str(e.get('from'), 'edge #%d from' % (i + 1))
            b = _str(e.get('to'), 'edge #%d to' % (i + 1))
            if a not in ids or b not in ids:
                raise InputError('edge #%d refers to an unknown step' % (i + 1))
            fmt = e.get('format')
            if fmt is not None and fmt not in ('text', 'json'):
                raise InputError("edge #%d format must be 'text' or 'json'" % (i + 1))
            needs = [r.lower() for r in _strlist(e.get('requires'), 'edge #%d requires' % (i + 1))]
            out_edges.append({'from': a, 'to': b, 'tokens': _num(e.get('tokens'), 'edge #%d tokens' % (i + 1), True), 'format': fmt, 'requires': needs, 'prompt_overhead_tokens': _num(e.get('prompt_overhead_tokens'), 'edge #%d prompt_overhead_tokens' % (i + 1), True)})
    groups = doc.get('rate_groups') or {}
    if not isinstance(groups, dict):
        raise InputError('rate_groups must be a mapping')
    out_groups = {}
    for g, v in groups.items():
        if not isinstance(v, dict):
            raise InputError('rate group %s must be a mapping' % safe(g))
        out_groups[str(g)] = {'rpm': _num(v.get('rpm'), 'rate group %s rpm' % safe(g), False, False), 'tpm': _num(v.get('tpm'), 'rate group %s tpm' % safe(g), False, False)}
    return {'name': doc.get('name') if isinstance(doc.get('name'), str) else 'workflow', 'steps': out_steps, 'edges': out_edges, 'rate_groups': out_groups, 'loop_limits': [x for x in doc.get('loop_limits') or [] if isinstance(x, dict)][:50]}

def load_workflow(path: str) -> Dict[str, Any]:
    return parse_workflow(load_doc(path), os.path.dirname(os.path.abspath(path)))
