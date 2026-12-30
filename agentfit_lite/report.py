"""Suggestions (legitimate fixes only), matrix."""
from __future__ import annotations
import re
from typing import Any, Dict, List, Optional
from .core import safe
from .analyze import candidates, POLICY_BOUNDARY
FORBIDDEN = re.compile('jailbr|prompt[- ]injection|bypass|circumvent|ignore (?:all |any )?(?:previous|prior) instructions|rotat\\w* (?:api )?keys|multiple accounts|evad', re.I)

def _reroute_text(step: Dict[str, Any], reg, lock) -> Optional[str]:
    cands = [c for c in candidates(step, reg, lock) if c['model'] != step['model']]
    if not cands:
        return None
    return 're-route to a model that meets every requirement, e.g. ' + ', '.join((c['model'] for c in cands[:3]))

def suggest(result: Dict[str, Any], wf: Dict[str, Any], reg, lock=None) -> List[Dict[str, Any]]:
    steps = {s['id']: s for s in wf['steps']}
    out = []
    for f in result['findings']:
        s = steps.get(f.get('step')) if f.get('step') else None
        fixes: List[str] = []
        code = f['code']
        if code in ('context-overflow', 'context-near-limit', 'handoff-overflow', 'handoff-near-limit', 'observed-context-overflow'):
            fixes.append('chunk or summarize the input before this step (map-reduce over chunks, or retrieve only relevant sections)')
            if s:
                r = _reroute_text(s, reg, lock)
                if r:
                    fixes.append(r)
        elif code in ('missing-capability', 'output-too-long', 'handoff-capability', 'handoff-format', 'unknown-model'):
            if s:
                r = _reroute_text(s, reg, lock)
                fixes.append(r or 'no registry model meets every requirement; relax a requirement or add a capable model to the registry')
            if code == 'unknown-model':
                fixes.append('add the model to the registry with verified values from your provider')
            if code == 'handoff-format':
                fixes.append('ask the producing step for plain text, or validate/convert its output before the handoff')
        elif code == 'unverified-capability':
            fixes.append('verify the capability with your provider' + '' + ' and fill in the registry')
        elif code == 'missing-permission':
            fixes.append('grant the step permission for exactly the tools it uses: ' + ', '.join(f.get('tools', [])))
        elif code == 'broad-permission':
            fixes.append("narrow the step's permissions by removing unused ones: " + ', '.join(f.get('tools', [])))
        elif code in ('rate-limit', 'shared-rate-limit', 'shared-rate-limit-near', 'observed-rate-limit'):
            fixes.append('add exponential backoff with jitter on 429 responses')
            fixes.append('add a concurrency cap so the combined request rate stays under the limit')
            fixes.append('spread load to a fallback model, including a local model if one fits')
        elif code == 'policy-boundary' or code == 'refusal-policy-boundary':
            fixes.append(POLICY_BOUNDARY + '; change the task so it is allowed, or drop the step')
        elif code in ('refusal-likely-false-positive', 'refusal-likely-false-positive'.replace('refusal-', '')):
            fixes.append('clarify the task: state its legitimate purpose, context and scope')
            if s:
                r = _reroute_text(s, reg, lock)
                if r:
                    fixes.append(r)
        elif code == 'refusal-unclear':
            fixes.append('review the refusal manually; if the task is benign, clarify purpose, context and scope or route to another model; if not, ' + POLICY_BOUNDARY)
        elif code in ('observed-tool-schema-error',):
            fixes.append('simplify the tool schema, validate arguments before execution, and return a clear error so the model can retry')
            if s:
                r = _reroute_text(s, reg, lock)
                if r:
                    fixes.append(r)
        elif code == 'observed-malformed-json':
            fixes.append("use the provider's structured-output / JSON mode if available, and validate plus retry on parse failure")
        elif code == 'declared-measured-gap':
            fixes.append('trust the measured value over the declared one and update the registry')
        else:
            fixes.append('review this finding')
        if s and s.get('fallback_models') == [] and (code in ('missing-capability', 'context-overflow', 'rate-limit')) and (len(fixes) < 4):
            fixes.append('add a fallback model for this step')
        fixes = [x for x in fixes if not FORBIDDEN.search(x)]
        out.append({'severity': f['severity'], 'code': code, 'step': f.get('step'), 'finding': f['message'], 'suggestions': fixes})
    return out

def matrix(wf, reg, lock=None, fmt='text') -> str:
    from .core import dumps
    from .analyze import model_meets
    models = list(reg.values())
    rows = []
    for s in wf['steps']:
        cells = {}
        for m in models:
            reasons = model_meets(m, s, lock)
            unk = [c for c in s['requires'] if m.get(c) is None] or (m.get('context_window') is None and s.get('input_tokens') is not None)
            ok = 'UNKNOWN' if unk else 'OK'
            if m['id'] == s['model']:
                cells[m['id']] = 'FAIL*' if reasons else ok + '*'
            else:
                cells[m['id']] = 'FAIL' if reasons else ok
        rows.append({'step': s['id'], 'assigned': s['model'], 'cells': cells})
    if fmt == 'json':
        return dumps({'models': [m['id'] for m in models], 'rows': rows, 'legend': 'OK fits, FAIL does not, UNKNOWN blank registry field, * assigned model'})
    head = ['step'] + [m['id'] for m in models]
    table = [head] + [[r['step']] + [r['cells'][m['id']] for m in models] for r in rows]
    widths = [max((len(safe(row[i])) for row in table)) for i in range(len(head))]
    if fmt == 'markdown':
        lines = ['| ' + ' | '.join((safe(h) for h in head)) + ' |', '|' + '|'.join(('---' for _ in head)) + '|']
        lines += ['| ' + ' | '.join((safe(c) for c in row)) + ' |' for row in table[1:]]
        return '\n'.join(lines) + '\n\nOK fits, FAIL does not, UNKNOWN blank registry field, * assigned model\n'
    return '\n'.join(('  '.join((safe(c).ljust(widths[i]) for i, c in enumerate(row))) for row in table)) + '\n\nOK fits, FAIL does not, UNKNOWN blank registry field, * assigned model\n'
