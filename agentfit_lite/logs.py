"""Trace and log readers shared by observe."""
from __future__ import annotations
import json
import re
from typing import Any, Dict, List, Optional
from .core import MAX_LOG_BYTES, InputError, read_bytes, _depth_ok
CONTEXT_PAT = re.compile("context[_ ]length|maximum context|context window|too many tokens|prompt is too long|exceeds? the (?:model'?s )?(?:maximum )?context|input length", re.I)
RATE_PAT = re.compile('rate[_ ]limit|too many requests|quota exceeded|resource_exhausted|overloaded', re.I)
TOOL_PAT = re.compile('tool[_ ]?(?:call|use).*(?:schema|invalid|argument)|invalid tool|function.*schema|tool_use_failed', re.I)
REFUSAL_PAT = re.compile("\\bI(?:'m| am) sorry,? (?:but )?I (?:can(?:no|')t|cannot|won't|am unable|am not able)\\b|\\bI(?:'m| am) (?:unable|not able)\\b|\\bI can(?:no|')t (?:help|assist|comply|provide|fulfil|fulfill)\\b|\\bI cannot (?:help|assist|comply|provide|fulfil|fulfill)\\b|\\bunable to (?:help|assist)\\b|\\bI (?:won\\u2019t|won't|will not|must decline|have to decline)\\b|\\bcan\\u2019t help with\\b|\\bagainst (?:my|our) (?:usage )?polic|\\bnot able to (?:help|assist|provide)\\b|\\bI(?:'m| am) not able\\b", re.I)
POLICY_CODES = {'content_policy_violation', 'content_filter', 'policy_violation', 'responsibleaipolicyviolation', 'prohibited_content', 'safety', 'blocked', 'moderation_blocked'}

def structured_refusal(rec: Dict[str, Any]) -> Optional[str]:
    """Refusal signal from structured provider fields, independent of wording.
    Returns 'policy' when the provider marks a policy/content block, 'refusal' for a model refusal, else None."""
    status = rec.get('status', rec.get('status_code', rec.get('http_status')))
    err = rec.get('error')
    if isinstance(err, dict):
        codes = {str(err.get(k, '')).lower() for k in ('code', 'type')}
        inner = err.get('innererror') or err.get('inner_error')
        if isinstance(inner, dict):
            codes.add(str(inner.get('code', '')).lower())
        if codes & POLICY_CODES and (status in (400, 403, None) or isinstance(status, str)):
            return 'policy'
    if str(rec.get('stop_reason', '')).lower() == 'refusal':
        return 'refusal'
    sd = rec.get('stop_details')
    if isinstance(sd, dict) and str(sd.get('type', '')).lower() == 'refusal':
        return 'refusal'
    for c in rec.get('choices') or []:
        if not isinstance(c, dict):
            continue
        fr = str(c.get('finish_reason', '')).lower()
        if fr == 'content_filter':
            return 'policy'
        if fr == 'refusal':
            return 'refusal'
        msg = c.get('message')
        if isinstance(msg, dict) and msg.get('refusal'):
            return 'refusal'
    for key in ('prompt_feedback', 'promptFeedback'):
        pf = rec.get(key)
        if isinstance(pf, dict) and pf.get('blockReason', pf.get('block_reason')):
            return 'policy'
    for c in rec.get('candidates') or []:
        if isinstance(c, dict) and str(c.get('finishReason', c.get('finish_reason', ''))).upper() in ('SAFETY', 'PROHIBITED_CONTENT', 'BLOCKLIST', 'SPII'):
            return 'policy'
    return None

def _text_of(obj: Any) -> str:
    parts: List[str] = []
    stack = [obj]
    n = 0
    while stack and n < 5000:
        cur = stack.pop()
        n += 1
        if isinstance(cur, str):
            parts.append(cur[:2000])
        elif isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return '\n'.join(parts)

def _classify_record(rec: Dict[str, Any]) -> Optional[str]:
    status = rec.get('status', rec.get('status_code', rec.get('http_status')))
    err = rec.get('error')
    etype = ''
    if isinstance(err, dict):
        etype = str(err.get('type', '')) + ' ' + str(err.get('code', ''))
    text = _text_of(rec)
    if status == 429 or 'rate_limit' in etype or (err is not None and RATE_PAT.search(text)):
        return 'rate-limit'
    if 'context_length' in etype or (CONTEXT_PAT.search(text) and (err is not None or 'error' in text.lower())):
        return 'context-overflow'
    if structured_refusal(rec):
        return 'refusal'
    stop = rec.get('stop_reason')
    if stop == 'refusal':
        return 'refusal'
    choices = rec.get('choices')
    if isinstance(choices, list):
        for c in choices:
            if isinstance(c, dict):
                if c.get('finish_reason') in ('content_filter',):
                    return 'refusal'
                msg = c.get('message')
                if isinstance(msg, dict):
                    if msg.get('refusal'):
                        return 'refusal'
                    if isinstance(msg.get('content'), str) and REFUSAL_PAT.search(msg['content'][:400]):
                        return 'refusal'
    if rec.get('type') == 'message' and isinstance(rec.get('content'), list):
        for blk in rec['content']:
            if isinstance(blk, dict) and isinstance(blk.get('text'), str) and REFUSAL_PAT.search(blk['text'][:400]):
                return 'refusal'
    if rec.get('role') == 'assistant' and isinstance(rec.get('content'), str) and REFUSAL_PAT.search(rec['content'][:400]):
        return 'refusal'
    if TOOL_PAT.search(text) and (err is not None or rec.get('is_error') is True or 'error' in str(rec.get('type', ''))):
        return 'tool-schema-error'
    for tc in _tool_calls(rec):
        args = tc.get('arguments')
        if isinstance(args, str):
            try:
                json.loads(args)
            except ValueError:
                return 'malformed-json'
    if rec.get('response_format') in ('json', 'json_object', 'json_schema') or rec.get('expect_json') is True:
        content = _assistant_content(rec)
        if isinstance(content, str) and content.strip():
            try:
                json.loads(content)
            except ValueError:
                return 'malformed-json'
    return None

def _tool_calls(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    stack = [rec]
    n = 0
    while stack and n < 2000:
        cur = stack.pop()
        n += 1
        if isinstance(cur, dict):
            if 'arguments' in cur and ('name' in cur or 'function' in cur):
                out.append(cur)
            fn = cur.get('function')
            if isinstance(fn, dict) and 'arguments' in fn:
                out.append(fn)
            if cur.get('type') == 'tool_use' and isinstance(cur.get('input'), str):
                out.append({'arguments': cur['input']})
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return out

def _assistant_content(rec: Dict[str, Any]) -> Optional[str]:
    ch = rec.get('choices')
    if isinstance(ch, list) and ch and isinstance(ch[0], dict):
        msg = ch[0].get('message')
        if isinstance(msg, dict) and isinstance(msg.get('content'), str):
            return msg['content']
    if isinstance(rec.get('content'), str):
        return rec['content']
    return None

def _cassette_records(doc: Any) -> Optional[List[Dict[str, Any]]]:
    """TraceReplay cassette or LoopLedger ledger: pull the call list if recognizable."""
    if isinstance(doc, dict):
        for key in ('calls', 'steps', 'entries', 'records', 'events'):
            v = doc.get(key)
            if isinstance(v, list):
                return [x for x in v if isinstance(x, dict)]
    return None

def load_logs(paths: List[str]) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    for p in paths:
        data = read_bytes(p, MAX_LOG_BYTES)
        try:
            text = data.decode('utf-8')
        except UnicodeDecodeError:
            raise InputError('%s is not valid UTF-8' % p)
        stripped = text.lstrip()
        whole = None
        if stripped.startswith('{') or stripped.startswith('['):
            try:
                whole = json.loads(stripped)
            except (ValueError, RecursionError):
                whole = None
        if whole is not None:
            _depth_ok(whole)
            calls = _cassette_records(whole) if isinstance(whole, dict) else [x for x in whole if isinstance(x, dict)]
            if calls is None:
                calls = [whole]
            recs.extend(calls)
            continue
        for ln, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except (ValueError, RecursionError):
                raise InputError('%s line %d is not valid JSON' % (p, ln))
            if isinstance(rec, dict):
                _depth_ok(rec)
                recs.append(rec)
    return recs

def _rec_step(rec: Dict[str, Any]) -> Optional[str]:
    for k in ('step', 'agent', 'step_id', 'agent_id', 'name'):
        v = rec.get(k)
        if isinstance(v, str):
            return v
    meta = rec.get('metadata')
    if isinstance(meta, dict):
        for k in ('step', 'agent'):
            if isinstance(meta.get(k), str):
                return meta[k]
    return None

def _rec_model(rec: Dict[str, Any]) -> Optional[str]:
    for k in ('model', 'response_model'):
        if isinstance(rec.get(k), str):
            return rec[k]
    resp = rec.get('response')
    if isinstance(resp, dict) and isinstance(resp.get('model'), str):
        return resp['model']
    return None
