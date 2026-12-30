"""Small safe YAML-subset parser used only when PyYAML is not installed.

Supports the subset CrewAI agents.yaml / tasks.yaml files use: nested block
mappings, plain / quoted scalars, and folded (>) or literal (|) block strings
with optional chomping indicators (-, +). Lists of scalars are supported too.
No tags, anchors, aliases, flow collections with nesting, or Python objects are
evaluated; unsupported constructs raise ValueError.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional
MAX_LINES = 20000
MAX_DEPTH = 20

def _scalar(v: str) -> Any:
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and (v[0] in ("'", '"')):
        inner = v[1:-1]
        return inner.replace("''", "'") if v[0] == "'" else inner.replace('\\"', '"').replace('\\n', '\n')
    low = v.lower()
    if low in ('true', 'yes', 'on'):
        return True
    if low in ('false', 'no', 'off'):
        return False
    if low in ('null', '~', ''):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    if v[:1] in ('&', '*', '!', '{', '['):
        if v.startswith('[') and v.endswith(']'):
            body = v[1:-1].strip()
            return [_scalar(x) for x in body.split(',')] if body else []
        raise ValueError('unsupported YAML construct: %s' % v[:20])
    return v

def _strip_comment(line: str) -> str:
    out, q = ([], None)
    for i, ch in enumerate(line):
        if q:
            out.append(ch)
            if ch == q:
                q = None
        elif ch in ("'", '"'):
            q = ch
            out.append(ch)
        elif ch == '#' and (i == 0 or line[i - 1] in ' \t'):
            break
        else:
            out.append(ch)
    return ''.join(out).rstrip()

class _P:

    def __init__(self, text: str):
        raw = text.replace('\r\n', '\n').replace('\r', '\n').split('\n')
        if len(raw) > MAX_LINES:
            raise ValueError('YAML too large')
        self.raw = raw
        self.i = 0

    def _indent(self, s: str) -> int:
        return len(s) - len(s.lstrip(' '))

    def _skip(self) -> None:
        while self.i < len(self.raw):
            s = self.raw[self.i]
            if s.strip() == '' or s.lstrip().startswith('#') or s.strip() in ('---', '...'):
                self.i += 1
            else:
                return

    def block_string(self, header: str, parent_indent: int) -> str:
        style = header[0]
        chomp = header[1:] if len(header) > 1 and header[1] in '-+' else ''
        lines: List[str] = []
        block_indent: Optional[int] = None
        while self.i < len(self.raw):
            s = self.raw[self.i]
            if s.strip() == '':
                lines.append('')
                self.i += 1
                continue
            ind = self._indent(s)
            if ind <= parent_indent:
                break
            if block_indent is None:
                block_indent = ind
            lines.append(s[block_indent:] if ind >= block_indent else s.lstrip(' '))
            self.i += 1
        while lines and lines[-1] == '':
            lines.pop()
            trailing_blank = True
        if style == '|':
            text = '\n'.join(lines)
        else:
            base = None
            for ln in lines:
                if ln.strip():
                    base = len(ln) - len(ln.lstrip(' '))
                    break
            base = base or 0
            pieces: List[str] = []
            prev_more = False
            blanks = 0
            started = False
            for ln in lines:
                if ln.strip() == '':
                    blanks += 1
                    continue
                more = ln.startswith(' ') and len(ln) - len(ln.lstrip(' ')) > base
                if not started:
                    pieces.append('\n' * blanks)
                elif more or prev_more:
                    pieces.append('\n' * (blanks + 1))
                else:
                    pieces.append('\n' * blanks if blanks else ' ')
                pieces.append(ln)
                prev_more = more
                blanks = 0
                started = True
            text = ''.join(pieces)
        if chomp == '-':
            return text
        return text + '\n' if lines else ''

    def parse_block(self, indent: int, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise ValueError('YAML nesting too deep')
        self._skip()
        if self.i >= len(self.raw):
            return None
        first = self.raw[self.i]
        if first.lstrip(' ').startswith('- ') or first.strip() == '-':
            return self.parse_list(indent, depth)
        return self.parse_map(indent, depth)

    def parse_list(self, indent: int, depth: int) -> List[Any]:
        out: List[Any] = []
        while True:
            self._skip()
            if self.i >= len(self.raw):
                break
            s = _strip_comment(self.raw[self.i])
            ind = self._indent(s)
            if ind < indent or not (s.lstrip(' ').startswith('- ') or s.strip() == '-'):
                break
            item = s.lstrip(' ')[1:].strip()
            self.i += 1
            out.append(_scalar(item) if item else None)
        return out

    def parse_map(self, indent: int, depth: int) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        while True:
            self._skip()
            if self.i >= len(self.raw):
                break
            s = _strip_comment(self.raw[self.i])
            ind = self._indent(s)
            if ind < indent:
                break
            if ind > indent:
                raise ValueError('unexpected indentation at line %d' % (self.i + 1))
            body = s.strip()
            if body.startswith('- '):
                break
            if ':' not in body:
                raise ValueError("expected 'key:' at line %d" % (self.i + 1))
            key, _, rest = body.partition(':')
            key = key.strip().strip('\'"')
            rest = rest.strip()
            self.i += 1
            if rest in ('>', '|', '>-', '|-', '>+', '|+'):
                out[key] = self.block_string(rest, ind)
            elif rest == '':
                self._skip()
                if self.i < len(self.raw) and self._indent(self.raw[self.i]) > ind:
                    out[key] = self.parse_block(self._indent(self.raw[self.i]), depth + 1)
                else:
                    out[key] = None
            else:
                out[key] = _scalar(rest)
        return out

def safe_load(text: str) -> Any:
    p = _P(text)
    p._skip()
    if p.i >= len(p.raw):
        return None
    return p.parse_block(p._indent(p.raw[p.i]), 0)
