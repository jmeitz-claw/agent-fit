"""Checks, handoffs, shared rate limits, solver, weakest link, suggestions, matrix."""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
from .core import CAPABILITIES, CONTEXT_WARN_RATIO, SEV_RANK
POLICY_BOUNDARY = 'policy boundary: do not route around'

def finding(sev: str, code: str, step: Optional[str], model: Optional[str], msg: str, **extra: Any) -> Dict[str, Any]:
    f = {'severity': sev, 'code': code, 'step': step, 'model': model, 'message': msg}
    f.update(extra)
    return f

def effective_context(model: Dict[str, Any], lock: Optional[Dict[str, Any]]) -> Tuple[Optional[float], str]:
    declared = model.get('context_window')
    if lock:
        m = (lock.get('models') or {}).get(model['id'])
        if isinstance(m, dict) and isinstance(m.get('effective_context_tokens'), (int, float)) and (not isinstance(m.get('effective_context_tokens'), bool)):
            eff = m['effective_context_tokens']
            if declared is None or eff < declared:
                return (eff, 'measured')
    return (declared, 'declared')

def model_meets(model: Dict[str, Any], step: Dict[str, Any], lock: Optional[Dict[str, Any]]=None) -> List[str]:
    """Reasons the model fails the step (empty = fits). Unknown (blank) capability counts as unverified, not a failure."""
    reasons = []
    for cap in step['requires']:
        if model.get(cap) is False:
            reasons.append('no ' + cap)
    need = step.get('input_tokens')
    ctx, _ = effective_context(model, lock)
    if need is not None and ctx is not None and (need > CONTEXT_WARN_RATIO * ctx):
        reasons.append('input %d tokens > 90%% of %d context' % (need, ctx))
    out = step.get('output_tokens')
    if out is not None and model.get('max_output_tokens') is not None and (out > model['max_output_tokens']):
        reasons.append('output %d > max output %d' % (out, model['max_output_tokens']))
    cat = step.get('policy_category')
    if cat and cat in model.get('declined_policy_categories', []):
        reasons.append('declares declining category ' + cat)
    return reasons

def check_steps(wf: Dict[str, Any], reg: Dict[str, Dict[str, Any]], lock: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    fs: List[Dict[str, Any]] = []
    for s in wf['steps']:
        sid, mid = (s['id'], s['model'])
        m = reg.get(mid)
        if m is None:
            fs.append(finding('high', 'unknown-model', sid, mid, 'model %r is not in the registry' % mid))
            continue
        for cap in s['requires']:
            v = m.get(cap)
            if v is False:
                fs.append(finding('high', 'missing-capability', sid, mid, 'step needs %s but model %s does not support it' % (cap, mid), capability=cap))
            elif v is None:
                fs.append(finding('low', 'unverified-capability', sid, mid, 'step needs %s; model %s leaves it blank in the registry' % (cap, mid), capability=cap))
        need = s['input_tokens']
        ctx, src = effective_context(m, lock)
        if need is not None and ctx:
            ratio = need / float(ctx)
            if ratio > 1.0:
                fs.append(finding('critical', 'context-overflow', sid, mid, 'input ~%d tokens exceeds %s context %d of %s' % (need, src, ctx, mid)))
            elif ratio > CONTEXT_WARN_RATIO:
                fs.append(finding('medium', 'context-near-limit', sid, mid, 'input ~%d tokens is %.0f%% of %s context %d of %s' % (need, ratio * 100, src, ctx, mid)))
        if s['output_tokens'] is not None and m.get('max_output_tokens') and (s['output_tokens'] > m['max_output_tokens']):
            fs.append(finding('medium', 'output-too-long', sid, mid, 'expected output %d tokens exceeds max output %d of %s' % (s['output_tokens'], m['max_output_tokens'], mid)))
        if s['permissions'] is not None:
            missing = [t for t in s['tools'] if t not in s['permissions']]
            if missing:
                fs.append(finding('high', 'missing-permission', sid, mid, 'step uses tools without permission: %s' % ', '.join(missing), tools=missing))
            unused = [p for p in s['permissions'] if p not in s['tools']]
            if unused:
                fs.append(finding('info', 'broad-permission', sid, mid, 'permissions granted but not needed: %s' % ', '.join(unused), tools=unused))
        if s['tools'] and m.get('tool_calling') is False and ('tool_calling' not in s['requires']):
            fs.append(finding('high', 'missing-capability', sid, mid, 'step uses tools but model %s does not support tool calling' % mid, capability='tool_calling'))
        if s['rpm'] is not None and m.get('rpm') and (s['rpm'] > m['rpm']):
            fs.append(finding('high', 'rate-limit', sid, mid, 'projected %.4g RPM exceeds %s limit %.4g RPM' % (s['rpm'], mid, m['rpm'])))
        if need is not None and s['rpm'] is not None and m.get('tpm'):
            tpm = need * s['rpm']
            if tpm > m['tpm']:
                fs.append(finding('high', 'rate-limit', sid, mid, 'projected ~%.4g input TPM exceeds %s limit %.4g TPM' % (tpm, mid, m['tpm'])))
        cat = s['policy_category']
        if cat and cat in m.get('declined_policy_categories', []):
            if s.get('task_is_benign') is True:
                fs.append(finding('medium', 'refusal-likely-false-positive', sid, mid, 'model %s declines category %r; the step is marked benign, so clarify purpose/scope or use another model' % (mid, cat)))
            else:
                fs.append(finding('high', 'policy-boundary', sid, mid, '%s: model %s declines category %r' % (POLICY_BOUNDARY, mid, cat)))
        if lock:
            lm = (lock.get('models') or {}).get(mid)
            if isinstance(lm, dict):
                fs.extend(declared_vs_measured(sid, m, lm))
    return fs

def declared_vs_measured(sid: Optional[str], m: Dict[str, Any], lm: Dict[str, Any]) -> List[Dict[str, Any]]:
    fs = []
    mid = m['id']
    eff = lm.get('effective_context_tokens')
    if isinstance(eff, (int, float)) and (not isinstance(eff, bool)) and m.get('context_window') and (eff < 0.9 * m['context_window']):
        fs.append(finding('medium', 'declared-measured-gap', sid, mid, 'measured effective context %d is below declared %d for %s' % (eff, m['context_window'], mid)))
    for key, cap in (('json_schema_adherence', 'json_output'), ('tool_call_fidelity', 'tool_calling')):
        v = lm.get(key)
        if isinstance(v, (int, float)) and (not isinstance(v, bool)) and (v < 1.0) and (m.get(cap) is not False):
            fs.append(finding('medium' if v < 0.5 else 'low', 'declared-measured-gap', sid, mid, 'measured %s %.2f for %s although %s is declared/unknown' % (key, v, mid, cap)))
    return fs

def check_handoffs(wf: Dict[str, Any], reg: Dict[str, Dict[str, Any]], lock: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    steps = {s['id']: s for s in wf['steps']}
    fs = []
    for e in wf['edges']:
        a, b = (steps[e['from']], steps[e['to']])
        mb = reg.get(b['model'])
        label = '%s -> %s' % (a['id'], b['id'])
        tokens = e.get('tokens')
        if tokens is None:
            tokens = a.get('output_tokens')
        overhead = e.get('prompt_overhead_tokens') or 0
        if mb is None:
            continue
        ctx, src = effective_context(mb, lock)
        if tokens is not None and ctx:
            total = tokens + overhead
            if total > ctx:
                fs.append(finding('critical', 'handoff-overflow', b['id'], b['model'], 'handoff %s: ~%d tokens from %s exceeds %s context %d of %s' % (label, total, a['id'], src, ctx, b['model']), edge=label))
            elif total > CONTEXT_WARN_RATIO * ctx:
                fs.append(finding('medium', 'handoff-near-limit', b['id'], b['model'], 'handoff %s: ~%d tokens from %s is %.0f%% of %s context %d of %s' % (label, total, a['id'], total / float(ctx) * 100, src, ctx, b['model']), edge=label))
        fmt = e.get('format') or a.get('output_format')
        wants_json = fmt == 'json' or 'json_output' in (e.get('requires') or [])
        if fmt == 'json' and b.get('output_format') is None and ('json' not in ' '.join(b['requires'])):
            pass
        if 'json' in (e.get('requires') or []) and mb.get('json_output') is False:
            fs.append(finding('high', 'handoff-format', b['id'], b['model'], 'handoff %s needs JSON input handling but %s lacks structured output' % (label, b['model']), edge=label))
        if fmt == 'json' and a['model'] in reg and (reg[a['model']].get('json_output') is False):
            fs.append(finding('medium', 'handoff-format', a['id'], a['model'], 'handoff %s expects JSON from %s, which lacks structured output' % (label, a['model']), edge=label))
        for r in e.get('requires') or []:
            if r in CAPABILITIES and mb.get(r) is False:
                fs.append(finding('high', 'handoff-capability', b['id'], b['model'], 'handoff %s requires %s but %s lacks it' % (label, r, b['model']), edge=label))
        del wants_json
    return fs

def check_shared_rates(wf: Dict[str, Any], reg: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for s in wf['steps']:
        g = s['rate_group'] or 'model:' + s['model']
        groups.setdefault(g, []).append(s)
    fs, summary = ([], [])
    for g, members in groups.items():
        if len(members) < 2 and g not in wf['rate_groups']:
            continue
        limit = (wf['rate_groups'].get(g) or {}).get('rpm')
        if limit is None:
            rpms = [reg[s['model']]['rpm'] for s in members if s['model'] in reg and reg[s['model']].get('rpm')]
            limit = min(rpms) if rpms else None
        total = 0.0
        crossing = None
        known = False
        for s in members:
            if s['rpm'] is None:
                continue
            known = True
            total += s['rpm']
            if limit and total > limit and (crossing is None):
                crossing = s['id']
        tpm_limit = (wf['rate_groups'].get(g) or {}).get('tpm')
        if tpm_limit is None:
            tpms = [reg[s['model']]['tpm'] for s in members if s['model'] in reg and reg[s['model']].get('tpm')]
            tpm_limit = min(tpms) if tpms else None
        tpm_total = 0.0
        tpm_known = False
        for s in members:
            if s['rpm'] is None:
                continue
            per = (s['input_tokens'] or 0) + (s['output_tokens'] or 0)
            if per:
                tpm_known = True
                tpm_total += per * s['rpm'] * max(1, s['concurrency'] or 1)
        row = {'group': g, 'steps': [s['id'] for s in members], 'projected_rpm': total if known else None, 'limit_rpm': limit, 'projected_tpm': tpm_total if tpm_known else None, 'limit_tpm': tpm_limit, 'utilization': total / limit if limit and known else None, 'first_step_over_limit': crossing}
        if limit and known:
            if total > limit:
                cap = max(1, int(limit // max(1.0, total / max(1, sum((1 for s in members if s['rpm']))))))
                row['suggested_concurrency_note'] = 'reduce combined request rate to <= %.4g RPM' % limit
                fs.append(finding('high', 'shared-rate-limit', crossing, None, 'rate group %s: steps %s together project %.4g RPM against a %.4g RPM limit; 429s start around step %s' % (g, ', '.join(row['steps']), total, limit, crossing), group=g))
                del cap
            elif total > 0.8 * limit:
                fs.append(finding('medium', 'shared-rate-limit-near', None, None, 'rate group %s: steps together project %.4g RPM, %.0f%% of the %.4g RPM limit' % (g, total, total / limit * 100, limit), group=g))
        if tpm_limit and tpm_known and (tpm_total > tpm_limit):
            fs.append(finding('high', 'shared-tpm-limit', None, None, 'rate group %s: steps %s together project ~%.4g TPM against a %.4g TPM limit; cap concurrency so combined tokens/minute stay under the limit' % (g, ', '.join(row['steps']), tpm_total, tpm_limit), group=g))
        summary.append(row)
    return (fs, summary)

def step_cost(model: Dict[str, Any], step: Dict[str, Any]) -> Optional[float]:
    if model.get('cost_in') is None and model.get('cost_out') is None:
        return None
    i = step.get('input_tokens') or 0
    o = step.get('output_tokens') or 0
    return (i * (model.get('cost_in') or 0) + o * (model.get('cost_out') or 0)) / 1000000.0

def candidates(step: Dict[str, Any], reg: Dict[str, Dict[str, Any]], lock: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in reg.values():
        if model_meets(m, step, lock):
            continue
        unverified = [c for c in step['requires'] if m.get(c) is None]
        if step['tools'] and m.get('tool_calling') is None and ('tool_calling' not in step['requires']):
            unverified.append('tool_calling')
        if step['tools'] and m.get('tool_calling') is False:
            continue
        c = step_cost(m, step)
        out.append({'model': m['id'], 'cost_usd': c, 'local': m.get('locality') == 'local', 'unverified': unverified, 'tools_unverified': bool(step.get('tools')) and m.get('tool_calling') is None})
    out.sort(key=lambda r: (len(r['unverified']) > 0, not r['local'] if r['cost_usd'] is None else False, r['cost_usd'] if r['cost_usd'] is not None else float('inf'), not r['local'], r['model']))
    out.sort(key=lambda r: (len(r['unverified']) > 0, r['model']))
    return out
SEV_WEIGHT = {'info': 0, 'low': 3, 'medium': 10, 'high': 25, 'critical': 45}

def weakest_link(wf: Dict[str, Any], findings: List[Dict[str, Any]]) -> Dict[str, Any]:
    per: Dict[str, float] = {s['id']: 0.0 for s in wf['steps']}
    worst_reason: Dict[str, Dict[str, Any]] = {}
    glob = 0.0
    for f in findings:
        w = SEV_WEIGHT[f['severity']]
        sid = f.get('step')
        if sid in per:
            per[sid] += w
            cur = worst_reason.get(sid)
            if cur is None or SEV_RANK[f['severity']] > SEV_RANK[cur['severity']]:
                worst_reason[sid] = f
        else:
            glob += w
    score = max(0.0, 100.0 - sum(per.values()) - glob)
    weakest = None
    if per and max(per.values()) > 0:
        weakest = max(wf['steps'], key=lambda s: per[s['id']])['id']
    return {'score': round(score, 1), 'weakest_step': weakest, 'why': worst_reason[weakest]['message'] if weakest else 'workflow-level findings' if glob else 'no findings', 'per_step_risk': {k: v for k, v in per.items()}}

def analyze(wf: Dict[str, Any], reg: Dict[str, Dict[str, Any]], lock: Optional[Dict[str, Any]]=None, log_findings: Optional[List[Dict[str, Any]]]=None) -> Dict[str, Any]:
    fs = check_steps(wf, reg, lock)
    fs += check_handoffs(wf, reg, lock)
    rf, groups = check_shared_rates(wf, reg)
    fs += rf
    if log_findings:
        fs += log_findings
    fs.sort(key=lambda f: -SEV_RANK[f['severity']])
    counts = {s: sum((1 for f in fs if f['severity'] == s)) for s in SEV_RANK}
    return {'tool': 'agentfit', 'workflow': wf['name'], 'findings': fs, 'counts': counts, 'rate_groups': groups, 'weakest_link': weakest_link(wf, fs), 'defaults_note': 'Registry numbers are example defaults, verify with your provider.'}
