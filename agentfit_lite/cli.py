"""AgentFit command line."""
from __future__ import annotations
from .core import PAID  # edition flag, always False in Lite
import argparse
import os
import sys
import tempfile
from typing import Any, Dict, List, Optional
from .core import InputError, __version__, atomic_write, dumps, load_registry, load_workflow, safe
from .analyze import analyze
from .report import matrix, suggest
PRO_MSG = "%s is available in AgentFit Pro"

def _err(msg: str) -> int:
    sys.stderr.write('agentfit: error: ' + safe(msg) + '\n')
    return 2

def _out(text: str, path: Optional[str]) -> None:
    text = safe(text) if not text.endswith('\n') else safe(text[:-1]) + '\n'
    if path:
        atomic_write(path, text)
    else:
        sys.stdout.write(text)

def _load_lock(path: Optional[str]):
    if not path:
        return None
    raise InputError('--lock ' + PRO_MSG % 'measured lockfiles')

def _load_all(a) -> Any:
    reg = load_registry(a.registry)
    wf = load_workflow(a.workflow)
    lock = _load_lock(getattr(a, 'lock', None))
    log_findings = None
    mined = None
    logs = getattr(a, 'logs', None)
    if logs:
        raise InputError('--logs ' + PRO_MSG % 'log mining')
    res = analyze(wf, reg, lock, log_findings)
    return (reg, wf, lock, res, mined)

def _fmt_findings(res) -> str:
    lines = ['AgentFit check: %s' % res['workflow']]
    if not res['findings']:
        lines.append('  no mismatches found')
    for f in res['findings']:
        where = ' [%s]' % f['step'] if f.get('step') else ''
        lines.append('  %-8s %-26s%s %s' % (f['severity'].upper(), f['code'], where, f['message']))
    wl = res['weakest_link']
    lines.append('Fitness score: %s/100' % wl['score'])
    if wl['weakest_step']:
        lines.append('Weakest link: %s (%s)' % (wl['weakest_step'], wl['why']))
    lines.append('Note: ' + res['defaults_note'])
    return '\n'.join(lines) + '\n'

def cmd_check(a) -> int:
    reg, wf, lock, res, mined = _load_all(a)
    if a.json:
        _out(dumps(res), a.output)
    else:
        txt = _fmt_findings(res)
        prof = _profile_lines(wf, reg)
        if prof:
            txt = txt.rstrip('\n') + '\n' + '\n'.join(prof) + '\n'
        _out(txt, a.output)
    return 0

def _profile_lines(wf, reg):
    """Static/measured per-step profile so check says something useful when nothing is declared."""
    rows = []
    for s in wf['steps']:
        inf = s.get('inference') or {}
        pass
        m = reg.get(s['model']) or {}
        ctx = m.get('context_window')
        est = s.get('input_tokens')
        hr = '%.1f%%' % (100.0 * (1 - est / float(ctx))) if ctx and est is not None else 'unknown'
        extra = ''
        if s.get('max_iter'):
            extra = ', max_iter %s (%s)' % (s['max_iter'], inf.get('max_iter_source', ''))
        rows.append('  %-26s ~%s tok static prompt, headroom %s of %s, requires %s%s' % (s['id'], est if est is not None else '?', hr, s['model'], ', '.join(s.get('requires') or []) or '-', extra))
        for src in inf.get('sources', []):
            rows.append('      from ' + src)
    if not rows:
        return []
    out = ['Inferred profile (static estimates, chars/4 + framework overhead; runtime inputs not included):'] + rows
    for l in wf.get('loop_limits') or []:
        out.append('  loop limit: recursion_limit %s (%s); each iteration resends the growing history' % (l['recursion_limit'], l['source']))
    used = []
    for s in wf['steps']:
        if s['model'] not in used:
            used.append(s['model'])
    reg_rows = []
    for mid in used:
        m = reg.get(mid)
        if not m:
            continue
        blanks = [k for k in REG_FIELDS if m.get(k) is None]
        if blanks:
            reg_rows.append('  %s: unknown (blank in registry, not verified): %s' % (mid, ', '.join(blanks)))
    if reg_rows:
        out.append('Registry fields reported as unknown, never as pass:')
        out.extend(reg_rows)
    out.append('  Measure real usage with: agentfit observe <trace> -w <workflow>')
    return out
REG_FIELDS = ['context_window', 'max_output_tokens', 'tool_calling', 'json_output', 'vision', 'streaming']

def cmd_suggest(a) -> int:
    reg, wf, lock, res, mined = _load_all(a)
    sug = suggest(res, wf, reg, lock)
    payload: Dict[str, Any] = {'workflow': wf['name'], 'suggestions': sug}
    if a.json:
        _out(dumps(payload), a.output)
        return 0
    lines = ['AgentFit suggestions: %s' % wf['name']]
    for s in sug:
        lines.append('  %-8s %s%s' % (s['severity'].upper(), s['code'], ' [%s]' % s['step'] if s.get('step') else ''))
        lines.append('      finding: ' + s['finding'])
        for x in s['suggestions']:
            lines.append('      -> ' + x)
    _out('\n'.join(lines) + '\n', a.output)
    return 0

def cmd_matrix(a) -> int:
    reg = load_registry(a.registry)
    wf = load_workflow(a.workflow)
    lock = _load_lock(getattr(a, 'lock', None))
    _out(matrix(wf, reg, lock, a.format), a.output)
    return 0

def cmd_import(a) -> int:
    from .importer import IMPORTERS
    from .core import dumps as _d
    if not os.path.exists(a.path):
        raise InputError('path not found: %s' % a.path)
    doc = IMPORTERS[a.framework](a.path)
    if not a.no_infer:
        from .importer import infer_details
        doc = infer_details(a.framework, a.path, doc)
    _out(_d(doc), a.output)
    return 0

def cmd_observe(a) -> int:
    from .observe import observe, apply_observed
    from .core import dumps as _d
    if not (a.growth > 0 and a.growth < 1000000.0):
        raise InputError('--growth must be positive and finite')
    obs = observe(a.traces)
    payload: Dict[str, Any] = {'observed': obs}
    lines = ['AgentFit observe: %d record(s)' % obs['records']]
    if a.workflow:
        reg = load_registry(a.registry)
        wf = load_workflow(a.workflow)
        filled = apply_observed(wf, obs, reg, a.growth)
        payload['headroom'] = filled
        for r in filled['steps']:
            hr = '%.1f%%' % r['headroom_pct'] if 'headroom_pct' in r else 'unknown'
            extra = ''
            if r.get('projected_overflow_at_growth'):
                extra = '; projected overflow if input grows %gx' % a.growth
            elif r.get('overflow_growth_factor'):
                extra = '; overflow projected at ~%gx growth' % r['overflow_growth_factor']
            lines.append('  %-24s prompt %s (%s), headroom %s%s, 429s %s, refusals %s' % (r['step'], r.get('measured_prompt_tokens', '?'), r.get('source', 'none'), hr, extra, r.get('rate_limit_events', 0), r.get('refusals', 0)))
        if filled['unmatched_trace_steps']:
            lines.append('  trace steps not in workflow: ' + ', '.join(filled['unmatched_trace_steps']))
        if a.write_workflow:
            measured_ids = {r['step'] for r in filled['steps'] if r.get('source') == 'measured'}
            doc = {'name': wf['name'], 'steps': [{k: v for k, v in s.items() if k not in ('input_tokens_source',)} for s in wf['steps']], 'edges': wf['edges']}
            for s in doc['steps']:
                if 'input_tokens' in s:
                    s['estimated_input_tokens'] = s.pop('input_tokens')
                    if s['estimated_input_tokens'] is not None and s['id'] in measured_ids:
                        s['token_source'] = 'measured'
                if 'output_tokens' in s and s['output_tokens'] is not None:
                    s['estimated_output_tokens'] = s.pop('output_tokens')
                s.pop('output_tokens', None)
            atomic_write(a.write_workflow, _d(doc))
    else:
        for st in obs['steps']:
            lines.append('  %-24s calls %d, max prompt %s, max completion %s, peak %s, 429s %d, refusals %d' % (st['step'], st['calls'], st['max_prompt_tokens'], st['max_completion_tokens'], st['peak_context_tokens'], st['rate_limit_events'], st['refusals']))
    for st in obs['steps']:
        if st.get('truncated_calls'):
            lines.append('  TRUNCATED %-14s %d of %d call(s) stopped at the output cap (%.0f%%); observed completion %s tokens; recommended minimum max_tokens >= %s' % (st['step'], st['truncated_calls'], st['calls'], 100.0 * st['truncation_rate'], st['max_completion_tokens'], st['recommended_min_max_tokens']))
    if a.workflow or a.registry or a.effective_context or a.declared_context:
        from .observe import context_defaults
        reg_c = load_registry(a.registry)
        cd = context_defaults(obs, reg_c, a.effective_context, a.declared_context)
        payload['context_defaults'] = cd
        for r in cd:
            flag = ''
            if r['effective_below_declared']:
                flag = '; effective context is below the declared context (%.1f%% of declared)' % r['effective_pct_of_declared']
            lines.append('  context %-16s model %s: declared %s, effective %s%s' % (r['step'], r['model'], r['declared_context'] if r['declared_context'] else 'unknown', r['effective_context'] if r['effective_context'] else 'unknown', flag))
    rc = 0
    if a.fail_on == 'truncation' and obs.get('truncated_calls'):
        lines.append('FAIL: %d truncated call(s) (--fail-on truncation)' % obs['truncated_calls'])
        rc = 1
    _out(_d(payload) if a.json else '\n'.join(lines) + '\n', a.output)
    return rc

def cmd_demo(a) -> int:
    from . import examples
    with tempfile.TemporaryDirectory(prefix='agentfit-demo-') as d:
        rp, wp, sp, lp = (os.path.join(d, n) for n in ('registry.json', 'workflow.json', 'sample_changelog.txt', 'run.jsonl'))
        for p, t in ((rp, examples.DEMO_REGISTRY), (wp, examples.DEMO_WORKFLOW), (sp, examples.DEMO_SAMPLE), (lp, examples.DEMO_LOGS)):
            with open(p, 'w', encoding='utf-8') as fh:
                fh.write(t)
        reg = load_registry(rp)
        wf = load_workflow(wp)
        mined = None
        res = analyze(wf, reg, None, mined['findings'] if mined else None)
        sys.stdout.write(safe('== agentfit check ==\n' + _fmt_findings(res)))
        ns = argparse.Namespace(json=False, output=None)
        sys.stdout.write(safe('\n== agentfit matrix ==\n' + matrix(wf, reg, None, 'text')))
        sug = suggest(res, wf, reg, None)
        sys.stdout.write('\n== agentfit suggest ==\n')
        for s in sug[:6]:
            sys.stdout.write(safe('  %s [%s]\n' % (s['code'], s.get('step')) + ''.join(('      -> %s\n' % x for x in s['suggestions']))))
        del ns
    return 0

class Parser(argparse.ArgumentParser):

    def error(self, message):
        raise InputError(message)

def build_parser() -> argparse.ArgumentParser:
    p = Parser(prog='agentfit', description='AgentFit %s: pre-run capability and policy-fit checks for multi-model agent workflows.' % __version__)
    p.add_argument('--version', action='version', version='agentfit ' + __version__ + ' (lite)')
    sub = p.add_subparsers(dest='cmd')

    def common(sp, logs=True):
        sp.add_argument('workflow')
        sp.add_argument('-r', '--registry', help='model registry YAML/JSON (default: bundled starter registry)')
        sp.add_argument('--json', action='store_true')
        sp.add_argument('-o', '--output')
    common(sub.add_parser('check', help='list mismatches with severity'))
    common(sub.add_parser('suggest', help='suggest legitimate fixes'))
    m = sub.add_parser('matrix', help='capability matrix of models against steps')
    m.add_argument('workflow')
    m.add_argument('-r', '--registry')
    m.add_argument('--format', choices=['text', 'markdown', 'json'], default='text')
    m.add_argument('-o', '--output')
    sub.add_parser('demo', help='run on bundled examples')
    ob = sub.add_parser('observe', help='measure per-step tokens, headroom, 429s and refusals from traces')
    ob.add_argument('traces', nargs='+')
    ob.add_argument('-w', '--workflow', help='workflow to fill with measured numbers and report headroom')
    ob.add_argument('-r', '--registry')
    ob.add_argument('--growth', type=float, default=2.0, help='input growth factor for projected overflow (default 2)')
    ob.add_argument('--write-workflow', help='write the workflow filled with measured token counts')
    ob.add_argument('--json', action='store_true')
    ob.add_argument('-o', '--output')
    ob.add_argument('--fail-on', choices=['truncation'], help='exit 1 if any call stopped at the output cap')
    ob.add_argument('--effective-context', type=int, help='effective server context (e.g. Ollama num_ctx default 4096)')
    ob.add_argument('--declared-context', type=int, help='declared/advertised model context, if not in the registry')
    ip = sub.add_parser('import', help='best-effort import of a framework project into an AgentFit workflow (JSON)')
    ip.add_argument('framework', choices=['crewai', 'langgraph', 'autogen', 'openai-agents'])
    ip.add_argument('path')
    ip.add_argument('-o', '--output')
    ip.add_argument('--no-infer', action='store_true', help='skip static inference of prompt sizes and capabilities')
    sub.add_parser('ci', help='ci is available in AgentFit Pro')
    sub.add_parser('probe', help='probe is available in AgentFit Pro')
    sub.add_parser('drift', help='drift is available in AgentFit Pro')
    sub.add_parser('mcp', help='mcp is available in AgentFit Pro')
    return p

def main(argv: Optional[List[str]]=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('ci', 'probe', 'drift', 'mcp'):
        sys.stderr.write('agentfit: ' + (PRO_MSG % argv[0]) + '\n')
        return 2
    try:
        p = build_parser()
        a = p.parse_args(argv)
        if not a.cmd:
            p.print_help()
            return 2
        if a.cmd in ('ci', 'probe', 'drift', 'mcp'):
            return _err(PRO_MSG % a.cmd)
        if getattr(a, 'timeout', 1) is not None and hasattr(a, 'timeout'):
            t = a.timeout
            if not (t > 0 and t <= 3600):
                raise InputError('--timeout must be between 0 and 3600 seconds')
        if getattr(a, 'retries', 0) is not None and hasattr(a, 'retries') and (not 0 <= a.retries <= 10):
            raise InputError('--retries must be between 0 and 10')
        if hasattr(a, 'binary_steps') and (not 0 <= a.binary_steps <= 10):
            raise InputError('--binary-steps must be between 0 and 10')
        if getattr(a, 'num_ctx', None) is not None and (not 256 <= a.num_ctx <= 10000000):
            raise InputError('--num-ctx must be between 256 and 10000000')
        if hasattr(a, 'tolerance') and (not 0 <= a.tolerance < 1000000.0):
            raise InputError('--tolerance must be zero or positive and finite')
        return {'check': cmd_check, 'suggest': cmd_suggest, 'matrix': cmd_matrix, 'ci': _paid_refusal_cmd, 'demo': cmd_demo, 'import': cmd_import, 'observe': cmd_observe, 'probe': _paid_refusal_cmd, 'drift': _paid_refusal_cmd, 'mcp': _paid_refusal_cmd}[a.cmd](a)
    except InputError as e:
        return _err(str(e))
    except BrokenPipeError:
        return 0
    except RecursionError:
        return _err('input nested too deeply')
    except (OSError, UnicodeError) as e:
        return _err(str(e))
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        if os.environ.get('AGENTFIT_DEBUG'):
            raise
        return _err('unexpected %s: %s' % (type(e).__name__, e))
if __name__ == '__main__':
    sys.exit(main())


def _paid_refusal_cmd(a):
    sys.stderr.write("agentfit: " + (PRO_MSG % a.cmd) + "\n")
    return 2
