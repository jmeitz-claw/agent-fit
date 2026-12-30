"""Best-effort importers: crewai | langgraph | autogen | openai-agents -> AgentFit workflow.

Anything inferred (model defaults, handoff order, tool names) is recorded in
"inferred" lists so reports can say what came from code and what was guessed.
"""
from __future__ import annotations
import ast
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from .core import InputError

def _yaml_loader():
    """PyYAML if installed, else the built-in safe subset parser (fallback only)."""
    try:
        import yaml
        return (yaml, False)
    except ImportError:
        from . import minyaml
        return (minyaml, True)
SKIP_DIRS = {'.git', 'node_modules', '.venv', 'venv', '__pycache__', 'site-packages', '.ipynb_checkpoints'}
DEFAULT_MODELS = {'openai-agents': 'gpt-4o', 'crewai': 'gpt-4o'}
FENCE = chr(96) * 3

def _walk(path: str, exts: Tuple[str, ...]) -> List[str]:
    if os.path.isfile(path):
        return [path]
    out = []
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in sorted(files):
            if f.endswith(exts):
                out.append(os.path.join(root, f))
    return sorted(out)[:500]

def _read(p: str) -> str:
    try:
        if os.path.getsize(p) > 5 * 1024 * 1024:
            return ''
        with open(p, encoding='utf-8', errors='replace') as fh:
            return fh.read()
    except OSError:
        return ''

def _sources(path: str) -> List[Tuple[str, str]]:
    out = []
    for p in _walk(path, ('.py', '.ipynb', '.md', '.mdx')):
        text = _read(p)
        if p.endswith('.py'):
            out.append((p, text))
        elif p.endswith('.ipynb'):
            try:
                nb = json.loads(text)
                src = '\n'.join((''.join(c.get('source', [])) for c in nb.get('cells', []) if c.get('cell_type') == 'code'))
                src = '\n'.join((l for l in src.splitlines() if not l.lstrip().startswith(('%', '!', '?'))))
                out.append((p, src))
            except (ValueError, AttributeError, TypeError):
                continue
        else:
            pat = re.escape(FENCE) + '(?:python|py)[^\\n]*\\n(.*?)' + re.escape(FENCE)
            for block in re.findall(pat, text, re.S):
                out.append((p, block))
    return out

def _parse(src: str) -> Optional[ast.Module]:
    try:
        return ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None

def _name(node: Optional[ast.AST]) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _name(node.func)
    return None

def _str(node: Optional[ast.AST]) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None

def _kw(call: ast.Call, key: str) -> Optional[ast.AST]:
    for k in call.keywords:
        if k.arg == key:
            return k.value
    return None

def _model_from_expr(node: Optional[ast.AST], assigns: Dict[str, ast.AST], depth: int=0) -> Optional[str]:
    if node is None or depth > 5:
        return None
    s = _str(node)
    if s:
        return s
    if isinstance(node, ast.Call):
        for key in ('model', 'model_name'):
            v = _str(_kw(node, key))
            if v:
                return v
        if node.args:
            v = _str(node.args[0])
            if v:
                return v
    if isinstance(node, ast.Name) and node.id in assigns:
        return _model_from_expr(assigns[node.id], assigns, depth + 1)
    return None

def _tool_names(node: Optional[ast.AST]) -> List[str]:
    out = []
    if isinstance(node, (ast.List, ast.Tuple)):
        for e in node.elts:
            n = _name(e)
            if n:
                out.append(n)
    return out

def _assigns(tree: ast.Module) -> Dict[str, ast.AST]:
    out: Dict[str, ast.AST] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            out[n.targets[0].id] = n.value
        elif isinstance(n, ast.FunctionDef):
            for st in ast.walk(n):
                if isinstance(st, ast.Return) and isinstance(st.value, ast.Call):
                    out[n.name] = st.value
    return out

def _env_model(path: str) -> Optional[str]:
    base = path if os.path.isdir(path) else os.path.dirname(path)
    for p in _walk(base, ('.env.example', '.env.sample')):
        m = re.search('^\\s*(?:OPENAI_MODEL_NAME|MODEL_NAME|MODEL)\\s*=\\s*[\'\\"]?([\\w.\\-:/]+)', _read(p), re.M)
        if m:
            return m.group(1)
    return None

class WF:

    def __init__(self, name: str):
        self.name = name
        self.steps: List[Dict[str, Any]] = []
        self.edges: List[Dict[str, Any]] = []
        self.notes: List[str] = []

    def step(self, sid: str, model: str, inferred: List[str], tools: Optional[List[str]]=None, source: str='') -> str:
        sid0, k = (sid, 2)
        while any((s['id'] == sid0 for s in self.steps)):
            sid0 = '%s_%d' % (sid, k)
            k += 1
        self.steps.append({'id': sid0, 'model': model, 'tools': tools or [], 'inferred': inferred, 'source': source})
        return sid0

    def edge(self, a: str, b: str, inferred: bool) -> None:
        if a != b and (not any((e['from'] == a and e['to'] == b for e in self.edges))):
            self.edges.append({'from': a, 'to': b, 'inferred': inferred})

    def doc(self) -> Dict[str, Any]:
        if not self.steps:
            raise InputError('importer found no agents in the given path')
        return {'name': self.name, 'steps': self.steps, 'edges': self.edges, 'import_notes': self.notes}

def import_crewai(path: str) -> Dict[str, Any]:
    wf = WF('crewai:' + os.path.basename(os.path.normpath(path)))
    env_model = _env_model(path)
    agents_yaml: Dict[str, Any] = {}
    yaml, fallback = _yaml_loader()
    if fallback:
        wf.notes.append('PyYAML not installed: agents.yaml read with built-in YAML subset parser')
    if yaml:
        for p in _walk(path, ('agents.yaml', 'agents.yml')):
            try:
                doc = yaml.safe_load(_read(p))
            except Exception:
                continue
            if isinstance(doc, dict):
                agents_yaml.update({k: v for k, v in doc.items() if isinstance(k, str)})
    agent_tools: Dict[str, List[str]] = {}
    agent_model: Dict[str, Optional[str]] = {}
    agent_src: Dict[str, str] = {}
    task_agent: Dict[str, str] = {}
    task_context: Dict[str, List[str]] = {}
    task_order: List[str] = []
    code_agents: List[str] = []
    for label, src in _sources(path):
        tree = _parse(src)
        if tree is None:
            continue
        assigns = _assigns(tree)
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef):
                for st in ast.walk(n):
                    if isinstance(st, ast.Return) and isinstance(st.value, ast.Call):
                        fn = _name(st.value.func)
                        if fn == 'Agent':
                            code_agents.append(n.name)
                            agent_tools[n.name] = _tool_names(_kw(st.value, 'tools'))
                            agent_model[n.name] = _model_from_expr(_kw(st.value, 'llm'), assigns)
                            agent_src[n.name] = label
                        elif fn == 'Task':
                            ag = _kw(st.value, 'agent')
                            if isinstance(ag, ast.Call):
                                task_agent[n.name] = _name(ag.func) or ''
                            ctx = _kw(st.value, 'context')
                            if isinstance(ctx, (ast.List, ast.Tuple)):
                                task_context[n.name] = [_name(e.func) if isinstance(e, ast.Call) else _name(e) or '' for e in ctx.elts]
            if isinstance(n, ast.Call) and _name(n.func) == 'Crew':
                tl = _kw(n, 'tasks')
                if isinstance(tl, (ast.List, ast.Tuple)):
                    task_order = [_name(e.func) if isinstance(e, ast.Call) else _name(e) or '' for e in tl.elts]
    names = list(agents_yaml.keys()) or list(dict.fromkeys(code_agents))
    for nm in names:
        inferred: List[str] = []
        model = agent_model.get(nm)
        if model is None and isinstance(agents_yaml.get(nm), dict):
            lm = agents_yaml[nm].get('llm')
            model = lm if isinstance(lm, str) else None
        if model is None:
            if env_model:
                model = env_model
                inferred.append('model from .env.example')
            else:
                model = DEFAULT_MODELS['crewai']
                inferred.append('model not declared; assumed CrewAI default ' + model)
        tools = agent_tools.get(nm, [])
        if tools:
            inferred.append('tools listed on agent; permissions are not declared in CrewAI configs')
        wf.step(nm, model, inferred, tools, os.path.relpath(agent_src[nm]) if nm in agent_src else '')
    ids = {s['id'] for s in wf.steps}
    for t, ctxs in task_context.items():
        b = task_agent.get(t)
        for c in ctxs:
            a = task_agent.get(c)
            if a in ids and b in ids:
                wf.edge(a, b, False)
    if not wf.edges:
        seq = [task_agent.get(t) for t in task_order] or [s['id'] for s in wf.steps]
        seq = [x for x in seq if x in ids]
        dedup: List[str] = []
        for x in seq:
            if not dedup or dedup[-1] != x:
                dedup.append(x)
        for i in range(len(dedup) - 1):
            wf.edge(dedup[i], dedup[i + 1], True)
        if len(dedup) > 1:
            wf.notes.append('handoffs inferred from sequential task/agent order')
    return wf.doc()

def import_openai_agents(path: str) -> Dict[str, Any]:
    wf = WF('openai-agents:' + os.path.basename(os.path.normpath(path)))
    for label, src in _sources(path):
        tree = _parse(src)
        if tree is None:
            continue
        assigns = _assigns(tree)
        var_step: Dict[str, str] = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and (_name(n.value.func) == 'Agent') and (len(n.targets) == 1) and isinstance(n.targets[0], ast.Name):
                call = n.value
                nm = _str(_kw(call, 'name')) or n.targets[0].id
                model = _model_from_expr(_kw(call, 'model'), assigns)
                inferred: List[str] = []
                if model is None:
                    model = DEFAULT_MODELS['openai-agents']
                    inferred.append('model not declared; assumed SDK default ' + model)
                tools = _tool_names(_kw(call, 'tools'))
                var_step[n.targets[0].id] = wf.step(nm, model, inferred, tools, os.path.relpath(label))
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and (_name(n.value.func) == 'Agent') and (len(n.targets) == 1) and isinstance(n.targets[0], ast.Name):
                src_id = var_step.get(n.targets[0].id)
                for key in ('handoffs', 'tools'):
                    lst = _kw(n.value, key)
                    if not isinstance(lst, (ast.List, ast.Tuple)):
                        continue
                    for e in lst.elts:
                        target = None
                        if isinstance(e, ast.Name):
                            target = var_step.get(e.id)
                        elif isinstance(e, ast.Call):
                            a = _kw(e, 'agent')
                            if isinstance(a, ast.Name):
                                target = var_step.get(a.id)
                            elif e.args and isinstance(e.args[0], ast.Name):
                                target = var_step.get(e.args[0].id)
                        if target and src_id:
                            wf.edge(src_id, target, False)
    return wf.doc()

def import_langgraph(path: str) -> Dict[str, Any]:
    wf = WF('langgraph:' + os.path.basename(os.path.normpath(path)))
    for label, src in _sources(path):
        tree = _parse(src)
        if tree is None:
            continue
        default_model = None
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
                fn = _name(n.value.func) or ''
                if fn.startswith('Chat') or fn == 'init_chat_model':
                    m = _str(_kw(n.value, 'model')) or _str(_kw(n.value, 'model_name')) or (_str(n.value.args[0]) if n.value.args else None)
                    if m:
                        default_model = m
        nodes: List[str] = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and _name(n.func) == 'add_node' and n.args:
                nm = _str(n.args[0]) or (_name(n.args[0]) if len(n.args) == 1 else None)
                if nm and nm not in nodes:
                    nodes.append(nm)
        for nm in nodes:
            inferred = ['model assumed from shared llm variable'] if default_model else ['model not found']
            wf.step(nm, default_model or 'unknown', inferred, [], os.path.relpath(label))
        ids = set(nodes)
        fn_node = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and _name(n.func) == 'add_node' and (len(n.args) >= 2) and _str(n.args[0]):
                fn_node[_name(n.args[1]) or ''] = _str(n.args[0])
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and n.name in fn_node and isinstance(n.returns, ast.Subscript) and (_name(n.returns.value) == 'Command'):
                sl = n.returns.slice
                if isinstance(sl, ast.Subscript):
                    sl = sl.slice
                elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
                for e in elts:
                    d = _str(e)
                    if d in ids:
                        wf.edge(fn_node[n.name], d, False)
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and _name(n.func) in ('add_edge', 'add_conditional_edges') and (len(n.args) >= 2):
                a = _str(n.args[0]) or _name(n.args[0])
                if _name(n.func) == 'add_conditional_edges':
                    mapping = n.args[2] if len(n.args) > 2 else _kw(n, 'path_map') or _kw(n, 'conditional_edge_mapping')
                    dests: List[Optional[str]] = []
                    if isinstance(mapping, ast.Dict):
                        dests = [_str(v) or _name(v) for v in mapping.values]
                    elif isinstance(mapping, (ast.List, ast.Tuple)):
                        dests = [_str(v) or _name(v) for v in mapping.elts]
                    for d in dests:
                        if a in ids and d in ids:
                            wf.edge(a, d, False)
                    continue
                b = _str(n.args[1]) or _name(n.args[1])
                if a in ids and b in ids:
                    wf.edge(a, b, False)
    return wf.doc()

def import_autogen(path: str) -> Dict[str, Any]:
    wf = WF('autogen:' + os.path.basename(os.path.normpath(path)))
    for label, src in _sources(path):
        tree = _parse(src)
        if tree is None:
            continue
        cfgs: Dict[str, str] = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                v = n.value
                lists = []
                if isinstance(v, ast.Call) and 'config_list' in (_name(v.func) or ''):
                    lists = [a for a in v.args if isinstance(a, ast.List)]
                if isinstance(v, ast.Dict):
                    for kk, vv in zip(v.keys, v.values):
                        if _str(kk) == 'config_list':
                            if isinstance(vv, ast.List):
                                lists.append(vv)
                            elif isinstance(vv, ast.Name) and vv.id in cfgs:
                                cfgs[n.targets[0].id] = cfgs[vv.id]
                        if _str(kk) == 'model' and _str(vv):
                            cfgs[n.targets[0].id] = _str(vv)
                for lst in lists:
                    for d in lst.elts:
                        if isinstance(d, ast.Dict):
                            for kk, vv in zip(d.keys, d.values):
                                if _str(kk) == 'model' and _str(vv):
                                    cfgs.setdefault(n.targets[0].id, _str(vv))
        var_step: Dict[str, str] = {}
        groups: List[List[str]] = []
        yaml_model = None
        try:
            import yaml
            base = path if os.path.isdir(path) else os.path.dirname(path)
            for yp in _walk(base, ('model_config.yaml',)):
                d = yaml.safe_load(_read(yp))
                if isinstance(d, dict) and isinstance(d.get('config'), dict) and isinstance(d['config'].get('model'), str):
                    yaml_model = d['config']['model']
        except Exception:
            pass
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and _name(n.func) in ('GroupChat', 'RoundRobinGroupChat', 'SelectorGroupChat'):
                ag = _kw(n, 'agents') or _kw(n, 'participants') or (n.args[0] if n.args else None)
                if isinstance(ag, (ast.List, ast.Tuple)):
                    groups.append([e.id for e in ag.elts if isinstance(e, ast.Name)])
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and (len(n.targets) == 1) and isinstance(n.targets[0], ast.Name):
                fn = _name(n.value.func) or ''
                if fn in ('AssistantAgent', 'ConversableAgent', 'UserProxyAgent'):
                    nm = _str(_kw(n.value, 'name')) or (_str(n.value.args[0]) if n.value.args else n.targets[0].id)
                    inferred: List[str] = []
                    model = None
                    lc = _kw(n.value, 'llm_config')
                    mc = _kw(n.value, 'model_client')
                    if lc is None and mc is not None and yaml_model:
                        model = yaml_model
                        inferred.append('model from model_config.yaml')
                    if isinstance(lc, ast.Name):
                        model = cfgs.get(lc.id)
                    elif isinstance(lc, ast.Dict):
                        for kk, vv in zip(lc.keys, lc.values):
                            if _str(kk) == 'model':
                                model = _str(vv)
                    if fn == 'UserProxyAgent' and (lc is None or (isinstance(lc, ast.Constant) and lc.value is False)):
                        model = 'no-model'
                        inferred.append('user proxy without llm_config (code execution or human input)')
                    if model is None:
                        model = 'unknown'
                        inferred.append('model not found in source')
                    var_step[n.targets[0].id] = wf.step(nm, model, inferred, [], os.path.relpath(label))
        for g in groups:
            ids = [var_step[x] for x in g if x in var_step]
            for i in range(len(ids) - 1):
                wf.edge(ids[i], ids[i + 1], True)
            if len(ids) > 1:
                wf.notes.append('group chat handoffs inferred as a chain in listed order')
    return wf.doc()
IMPORTERS = {'crewai': import_crewai, 'langgraph': import_langgraph, 'autogen': import_autogen, 'openai-agents': import_openai_agents}
CHARS_PER_TOKEN = 4.0
FRAMEWORK_OVERHEAD_TOKENS = 300
DEFAULT_MAX_ITER = {'crewai': 20}

def _tok(chars: int) -> int:
    return int(round(chars / CHARS_PER_TOKEN))

def _strings_in(node: Optional[ast.AST]) -> Tuple[int, List[str]]:
    """Total characters of string literals inside an expression (incl. f-string literal parts)."""
    if node is None:
        return (0, [])
    total, parts = (0, [])
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            total += len(n.value)
            parts.append(n.value)
    return (total, parts)
VISION_WORDS = re.compile('\\b(image|images|screenshot|photo|vision|picture)\\b', re.I)

def _yaml_docs(path: str, basename: str) -> List[Tuple[str, Dict[str, Any]]]:
    yaml, _ = _yaml_loader()
    out = []
    base = path if os.path.isdir(path) else os.path.dirname(path)
    for p in _walk(base, (basename,)):
        try:
            d = yaml.safe_load(_read(p))
        except Exception:
            continue
        if isinstance(d, dict):
            out.append((p, d))
    return out

def _yaml_line(path: str, key: str) -> str:
    for i, line in enumerate(_read(path).splitlines(), 1):
        if re.match('^%s\\s*:' % re.escape(key), line):
            return '%s:%d' % (os.path.basename(path), i)
    return os.path.basename(path)

def infer_details(framework: str, path: str, doc: Dict[str, Any]) -> Dict[str, Any]:
    """Attach static estimates to imported steps: prompt size, tools, implied capabilities, iteration multipliers.
    Every inferred value carries a source 'file:line'."""
    steps = {s['id']: s for s in doc['steps']}
    info: Dict[str, Dict[str, Any]] = {sid: {'chars': 0, 'sources': [], 'requires': set(), 'tools': set(), 'max_iter': None, 'tasks': []} for sid in steps}
    base_dir = path if os.path.isdir(path) else os.path.dirname(path)

    def add(sid: str, chars: int, src: str, what: str) -> None:
        if sid in info and chars > 0:
            info[sid]['chars'] += chars
            info[sid]['sources'].append('%s (%s, ~%d tok)' % (src, what, _tok(chars)))
    trees = []
    for label, src in _sources(path):
        if framework == 'crewai' and label.endswith(('.md', '.mdx')):
            continue
        t = _parse(src)
        if t is not None:
            trees.append((label, t))
    if framework == 'crewai':
        agents_yaml = {}
        for p, d in _yaml_docs(path, 'agents.yaml'):
            for k, v in d.items():
                if isinstance(v, dict):
                    agents_yaml[k] = (p, v)
        tasks_yaml = {}
        for p, d in _yaml_docs(path, 'tasks.yaml'):
            for k, v in d.items():
                if isinstance(v, dict):
                    tasks_yaml[k] = (p, v)
        method_agent: Dict[str, str] = {}
        task_info: Dict[str, Dict[str, Any]] = {}
        for label, t in trees:
            rel = os.path.relpath(label, base_dir) if os.path.isdir(path) else os.path.basename(label)
            for n in ast.walk(t):
                if isinstance(n, ast.FunctionDef):
                    for st in ast.walk(n):
                        if isinstance(st, ast.Return) and isinstance(st.value, ast.Call):
                            fn = _name(st.value.func)
                            if fn == 'Agent':
                                method_agent[n.name] = n.name
                                sid = n.name
                                for key in ('role', 'goal', 'backstory'):
                                    c, _ = _strings_in(_kw(st.value, key))
                                    add(sid, c, '%s:%d' % (rel, st.lineno), key)
                                mi = _kw(st.value, 'max_iter')
                                if isinstance(mi, ast.Constant) and isinstance(mi.value, int) and (sid in info):
                                    info[sid]['max_iter'] = (mi.value, '%s:%d' % (rel, st.lineno))
                            elif fn == 'Task':
                                task_info[n.name] = {'node': st.value, 'rel': rel, 'line': st.lineno, 'agent': None}
        for label, t in trees:
            for n in ast.walk(t):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and (n.func.attr in task_info) and n.args:
                    a = n.args[0]
                    if isinstance(a, ast.Name):
                        task_info[n.func.attr]['agent_var'] = a.id
        var_agent: Dict[str, str] = {}
        for label, t in trees:
            for n in ast.walk(t):
                if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and (len(n.targets) == 1) and isinstance(n.targets[0], ast.Name):
                    fn = _name(n.value.func)
                    if fn and (fn.endswith('_agent') or fn in info):
                        var_agent[n.targets[0].id] = fn
        for tname, ti in task_info.items():
            node = ti['node']
            ag = _kw(node, 'agent')
            agent = _name(ag.func) if isinstance(ag, ast.Call) else None
            if agent is None and isinstance(ag, ast.Name):
                agent = var_agent.get(ag.id, ag.id if ag.id in info else None)
                if agent is None and ti.get('agent_var') is None:
                    ti['agent_var'] = ag.id
            if agent is None and ti.get('agent_var'):
                agent = var_agent.get(ti['agent_var'])
            ti['agent'] = agent
            cfg = _str(_kw(node, 'config'))
            tkey = tname
            chars = 0
            srcs = []
            if tkey in tasks_yaml:
                p, d = tasks_yaml[tkey]
                for key in ('description', 'expected_output'):
                    v = d.get(key)
                    if isinstance(v, str):
                        chars += len(v)
                        srcs.append('%s (%s)' % (_yaml_line(p, tkey), key))
            c, _ = _strings_in(_kw(node, 'description'))
            c2, _ = _strings_in(_kw(node, 'expected_output'))
            if c + c2:
                chars += c + c2
                srcs.append('%s:%d (description/expected_output)' % (ti['rel'], ti['line']))
            ti['chars'], ti['srcs'] = (chars, srcs)
            oj = _kw(node, 'output_json') or _kw(node, 'output_pydantic')
            ti['json'] = oj is not None
            ctx = _kw(node, 'context')
            ti['context'] = [_name(e.func) if isinstance(e, ast.Call) else _name(e) or '' for e in ctx.elts] if isinstance(ctx, (ast.List, ast.Tuple)) else []
        for sid, (p, d) in agents_yaml.items():
            for key in ('role', 'goal', 'backstory'):
                v = d.get(key)
                if isinstance(v, str):
                    add(sid, len(v), _yaml_line(p, sid), key)
        for tname, ti in task_info.items():
            agent = ti['agent']
            if agent not in info:
                cands = [k for k in info if agent and (k.startswith(agent) or agent.startswith(k))]
                agent = cands[0] if len(cands) == 1 else agent
            if agent not in info:
                continue
            ti['agent'] = agent
            ctx_chars = sum((task_info[c]['chars'] for c in ti['context'] if c in task_info))
            total = ti['chars'] + ctx_chars
            info[agent]['tasks'].append((total, tname, ti))
        for sid, inf in info.items():
            if inf['tasks']:
                best = max(inf['tasks'], key=lambda x: x[0])
                add(sid, best[2]['chars'], '; '.join(best[2]['srcs']) or 'task', 'task ' + best[1])
                ctx_chars = sum((task_info[c]['chars'] for c in best[2]['context'] if c in task_info))
                if ctx_chars:
                    add(sid, ctx_chars, 'task context of ' + best[1], 'context outputs')
            if inf['max_iter'] is None:
                inf['max_iter'] = (DEFAULT_MAX_ITER['crewai'], 'CrewAI default max_iter (framework default)')
    elif framework == 'openai-agents':
        var_step = {}
        for label, t in trees:
            rel = os.path.basename(label)
            for n in ast.walk(t):
                if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and (_name(n.value.func) == 'Agent') and isinstance(n.targets[0], ast.Name):
                    nm = _str(_kw(n.value, 'name')) or n.targets[0].id
                    var_step[n.targets[0].id] = nm
            for n in ast.walk(t):
                if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and (_name(n.value.func) == 'Agent') and isinstance(n.targets[0], ast.Name):
                    sid = var_step[n.targets[0].id]
                    c, parts = _strings_in(_kw(n.value, 'instructions'))
                    add(sid, c, '%s:%d' % (rel, n.lineno), 'instructions')
                    if _kw(n.value, 'output_type') is not None and sid in info:
                        info[sid]['requires'].add('json_output')
                        info[sid]['sources'].append('%s:%d (output_type -> json_output)' % (rel, n.lineno))
                    tools = _kw(n.value, 'tools')
                    if isinstance(tools, (ast.List, ast.Tuple)):
                        for e in tools.elts:
                            if isinstance(e, ast.Call) and _name(e.func) == 'as_tool' and isinstance(e.func, ast.Attribute) and isinstance(e.func.value, ast.Name):
                                tgt = var_step.get(e.func.value.id)
                                if tgt and (not any((x['from'] == sid and x['to'] == tgt for x in doc['edges']))):
                                    doc['edges'].append({'from': sid, 'to': tgt, 'inferred': False, 'kind': 'agent-as-tool'})
        for s in doc['steps']:
            s['tools'] = [x for x in s['tools'] if x != 'as_tool'] + ['agent:' + e['to'] for e in doc['edges'] if e['from'] == s['id'] and e.get('kind') == 'agent-as-tool']
    else:
        for label, t in trees:
            rel = os.path.basename(label)
            sys_chars = 0
            sys_src = None
            for n in ast.walk(t):
                if isinstance(n, ast.Call) and _name(n.func) in ('SystemMessage',):
                    c, _ = _strings_in(n)
                    sys_chars += c
                    sys_src = '%s:%d' % (rel, n.lineno)
            for n in ast.walk(t):
                if isinstance(n, ast.Call) and (_name(n.func) or '').startswith('make_system_prompt'):
                    c, _ = _strings_in(n)
                    sys_chars = max(sys_chars, c)
                    sys_src = '%s:%d' % (rel, n.lineno)
                if isinstance(n, ast.keyword) and n.arg in ('prompt',):
                    pass
            for n in ast.walk(t):
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and (n.targets[0].id in ('system_prompt', 'prompt')):
                    c, _ = _strings_in(n.value)
                    if c:
                        sys_chars = max(sys_chars, c)
                        sys_src = '%s:%d' % (rel, n.lineno)
            for n in ast.walk(t):
                if isinstance(n, ast.Dict):
                    for kk, vv in zip(n.keys, n.values):
                        if _str(kk) == 'role' and _str(vv) == 'system':
                            pass
            for n in ast.walk(t):
                if isinstance(n, (ast.Assign,)) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str) and isinstance(n.targets[0], ast.Name) and ('prompt' in n.targets[0].id.lower()):
                    sys_chars += len(n.value.value)
                    sys_src = sys_src or '%s:%d' % (rel, n.lineno)
            for n in ast.walk(t):
                if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and (_name(n.value.func) in ('AssistantAgent', 'ConversableAgent', 'UserProxyAgent')):
                    nm = _str(_kw(n.value, 'name')) or n.targets[0].id
                    c, _ = _strings_in(_kw(n.value, 'system_message'))
                    add(nm, c, '%s:%d' % (rel, n.lineno), 'system_message')
            for n in ast.walk(t):
                if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and (len(n.targets) == 1) and isinstance(n.targets[0], ast.Name):
                    tl = _kw(n.value, 'tools')
                    names = None
                    if isinstance(tl, (ast.List, ast.Tuple)) and tl.elts:
                        names = [(_name(e.func) if isinstance(e, ast.Call) else _name(e)) or '?' for e in tl.elts]
                    elif len(n.value.args) >= 2 and isinstance(n.value.args[1], (ast.List, ast.Tuple)) and n.value.args[1].elts and ((_name(n.value.func) or '') in ('create_react_agent', 'create_agent')):
                        tl = n.value.args[1]
                        names = [(_name(e.func) if isinstance(e, ast.Call) else _name(e)) or '?' for e in tl.elts]
                    if not names:
                        continue
                    var = n.targets[0].id
                    cands = [sid for sid in info if sid == var or var in (sid + '_agent', sid + '_node')]
                    if not cands:
                        fns = set()
                        for fd in ast.walk(t):
                            if isinstance(fd, ast.FunctionDef):
                                for c in ast.walk(fd):
                                    if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and isinstance(c.func.value, ast.Name) and (c.func.value.id == var):
                                        fns.add(fd.name)
                        for c in ast.walk(t):
                            if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and (c.func.attr == 'add_node') and (len(c.args) >= 2) and isinstance(c.args[1], ast.Name) and (c.args[1].id in fns) and (_str(c.args[0]) in info):
                                cands.append(_str(c.args[0]))
                    for sid in cands:
                        info[sid]['tools'].update(names)
                        info[sid]['sources'].append('%s:%d (tools: %s -> tool_calling)' % (rel, n.lineno, ', '.join(names)))
            if any((isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and (n.func.attr == 'with_structured_output') for n in ast.walk(t))):
                ln = min((n.lineno for n in ast.walk(t) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and (n.func.attr == 'with_structured_output')))
                for sid in info:
                    if 'supervisor' in sid:
                        info[sid]['requires'].add('json_output')
                        info[sid]['sources'].append('%s:%d (with_structured_output -> json_output)' % (rel, ln))
            lims = []
            for n in ast.walk(t):
                if isinstance(n, ast.Dict):
                    for kk, vv in zip(n.keys, n.values):
                        if _str(kk) == 'recursion_limit' and isinstance(vv, ast.Constant) and isinstance(vv.value, int):
                            lims.append((vv.value, '%s:%d' % (rel, n.lineno)))
            if lims:
                doc.setdefault('loop_limits', []).extend(({'recursion_limit': v, 'source': src} for v, src in lims))
            if sys_chars:
                for sid in info:
                    if not info[sid]['chars']:
                        add(sid, sys_chars, sys_src or rel, 'system prompt')
    for s in doc['steps']:
        inf = info[s['id']]
        tools = list(s.get('tools') or [])
        if inf['tools']:
            s['tools'] = sorted(set(tools) | inf['tools'])
            tools = s['tools']
        if tools:
            inf['requires'].add('tool_calling')
        text_all = ' '.join(inf['sources'])
        est = _tok(inf['chars']) + FRAMEWORK_OVERHEAD_TOKENS if inf['chars'] else None
        if est is not None:
            s['estimated_input_tokens'] = est
            s['inference'] = {'prompt_tokens_estimate': est, 'sources': inf['sources'], 'method': 'chars/4 of static prompt text + ~%d framework overhead' % FRAMEWORK_OVERHEAD_TOKENS}
        if inf['requires']:
            s['requires'] = sorted(set(s.get('requires') or []) | inf['requires'])
        if inf['max_iter']:
            s['max_iter'] = inf['max_iter'][0]
            s.setdefault('inference', {})['max_iter_source'] = inf['max_iter'][1]
        del text_all
    doc['inference'] = 'static estimates; verify with agentfit observe on a real trace'
    return doc
