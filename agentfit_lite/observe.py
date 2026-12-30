"""agentfit observe: measure real token use from traces and fill a workflow."""
from __future__ import annotations
from typing import Any, Dict, List, Optional
from .logs import load_logs, _classify_record, _rec_step, _rec_model

def _usage(rec: Dict[str, Any]) -> Dict[str, Optional[int]]:
    u = rec.get('usage') if isinstance(rec.get('usage'), dict) else {}
    resp = rec.get('response')
    if not u and isinstance(resp, dict) and isinstance(resp.get('usage'), dict):
        u = resp['usage']

    def pick(*keys):
        for k in keys:
            v = u.get(k, rec.get(k))
            if isinstance(v, int) and (not isinstance(v, bool)) and (v >= 0):
                return v
        return None
    return {'prompt': pick('prompt_tokens', 'input_tokens', 'prompt_eval_count'), 'completion': pick('completion_tokens', 'output_tokens', 'eval_count')}
TRUNCATED = ('length', 'max_tokens', 'model_length')

def _finish_reasons(rec: Dict[str, Any]) -> List[str]:
    out = []
    for k in ('finish_reason', 'stop_reason', 'done_reason'):
        v = rec.get(k)
        if isinstance(v, str):
            out.append(v)
    ch = rec.get('choices')
    if isinstance(ch, list):
        for c in ch:
            if isinstance(c, dict) and isinstance(c.get('finish_reason'), str):
                out.append(c['finish_reason'])
    resp = rec.get('response')
    if isinstance(resp, dict):
        out.extend(_finish_reasons({k: v for k, v in resp.items() if k != 'response'}))
    return out

def _num_ctx(rec: Dict[str, Any]) -> Optional[int]:
    for holder in (rec, rec.get('request'), rec.get('options'), rec.get('body')):
        if isinstance(holder, dict):
            opts = holder.get('options') if isinstance(holder.get('options'), dict) else holder
            v = opts.get('num_ctx') if isinstance(opts, dict) else None
            if isinstance(v, int) and (not isinstance(v, bool)) and (v > 0):
                return v
    return None

def observe(paths: List[str]) -> Dict[str, Any]:
    recs = load_logs(paths)
    steps: Dict[str, Dict[str, Any]] = {}
    for rec in recs:
        sid = _rec_step(rec) or _rec_model(rec) or 'unknown'
        st = steps.setdefault(sid, {'step': sid, 'model': _rec_model(rec), 'calls': 0, 'prompt_tokens': [], 'completion_tokens': [], 'rate_limit_events': 0, 'refusals': 0, 'other_failures': {}, 'truncated_calls': 0, 'num_ctx': []})
        st['calls'] += 1
        u = _usage(rec)
        if u['prompt'] is not None:
            st['prompt_tokens'].append(u['prompt'])
        if u['completion'] is not None:
            st['completion_tokens'].append(u['completion'])
        if any((fr in TRUNCATED for fr in _finish_reasons(rec))):
            st['truncated_calls'] += 1
        nc = _num_ctx(rec)
        if nc:
            st['num_ctx'].append(nc)
        kind = _classify_record(rec)
        if kind == 'rate-limit':
            st['rate_limit_events'] += 1
        elif kind == 'refusal':
            st['refusals'] += 1
        elif kind:
            st['other_failures'][kind] = st['other_failures'].get(kind, 0) + 1
    out = []
    for st in steps.values():
        p, c = (st.pop('prompt_tokens'), st.pop('completion_tokens'))
        st['measured_calls_with_usage'] = len(p)
        st['max_prompt_tokens'] = max(p) if p else None
        st['mean_prompt_tokens'] = round(sum(p) / len(p), 1) if p else None
        st['max_completion_tokens'] = max(c) if c else None
        st['peak_context_tokens'] = max((a + b for a, b in zip(p, c + [0] * len(p))), default=None) if p else None
        if p and c and (len(c) == len(p)):
            st['peak_context_tokens'] = max((a + b for a, b in zip(p, c)))
        st['truncation_rate'] = round(st['truncated_calls'] / st['calls'], 3) if st['calls'] else 0.0
        mc = st['max_completion_tokens']
        st['recommended_min_max_tokens'] = (int(mc * 1.5 + 0.999) if st['truncated_calls'] else mc) if mc else None
        ncs = st.pop('num_ctx')
        st['request_num_ctx'] = min(ncs) if ncs else None
        out.append(st)
    return {'records': len(recs), 'steps': out, 'truncated_calls': sum((x['truncated_calls'] for x in out))}

def apply_observed(wf: Dict[str, Any], obs: Dict[str, Any], reg: Dict[str, Dict[str, Any]], growth: float=2.0) -> Dict[str, Any]:
    by = {s['step']: s for s in obs['steps']}
    rows = []
    for s in wf['steps']:
        o = by.get(s['id'])
        row: Dict[str, Any] = {'step': s['id'], 'model': s['model']}
        if o and o.get('max_prompt_tokens') is not None:
            s['input_tokens'] = o['max_prompt_tokens']
            if o.get('max_completion_tokens') is not None:
                s['output_tokens'] = o['max_completion_tokens']
            row['measured_prompt_tokens'] = o['max_prompt_tokens']
            row['measured_completion_tokens'] = o.get('max_completion_tokens')
            row['source'] = 'measured'
        elif s.get('input_tokens') is not None:
            row['measured_prompt_tokens'] = s['input_tokens']
            row['source'] = 'declared-or-inferred'
        m = reg.get(s['model'])
        ctx = m.get('context_window') if m else None
        peak = (o or {}).get('peak_context_tokens') or row.get('measured_prompt_tokens')
        if ctx and peak is not None:
            row['context_window'] = ctx
            row['headroom_pct'] = round(100.0 * (1 - peak / float(ctx)), 1)
            grown = peak * growth
            row['growth_factor'] = growth
            row['projected_tokens_at_growth'] = int(round(grown))
            row['projected_overflow_at_growth'] = grown > ctx
            if not row['projected_overflow_at_growth']:
                row['overflow_growth_factor'] = round(ctx / float(peak), 1) if peak else None
        if o:
            row['rate_limit_events'] = o['rate_limit_events']
            row['refusals'] = o['refusals']
        rows.append(row)
    unmatched = [k for k in by if k not in {s['id'] for s in wf['steps']}]
    return {'steps': rows, 'unmatched_trace_steps': unmatched}

def context_defaults(obs: Dict[str, Any], reg: Dict[str, Dict[str, Any]], effective: Optional[int]=None, declared: Optional[int]=None) -> List[Dict[str, Any]]:
    """Compare declared (advertised) context with the effective server context (num_ctx or --effective-context)."""
    rows = []
    for st in obs['steps']:
        m = reg.get(st.get('model') or '') or {}
        dec = declared or m.get('declared_context_window') or m.get('context_window')
        eff = effective or st.get('request_num_ctx') or m.get('effective_context_window')
        row = {'step': st['step'], 'model': st.get('model'), 'declared_context': dec, 'effective_context': eff, 'peak_context_tokens': st.get('peak_context_tokens')}
        if dec and eff:
            row['effective_below_declared'] = eff < dec
            row['effective_pct_of_declared'] = round(100.0 * eff / dec, 1)
        else:
            row['effective_below_declared'] = None
        rows.append(row)
    return rows
