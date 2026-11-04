"""Small strict Galaxy interpreter for the map's business rules.

No eval/exec of map text. Unknown syntax, identifiers and natives are errors.
Arrays are bounded, sparse and lazily materialized (the map declares enormous
UI/observer arrays). Game-engine handles must be provided by the host.
"""
import ast
import bisect
import copy
import math
import operator
import re
from dataclasses import dataclass
from pathlib import Path
from .transaction import setitem


class GalaxyError(RuntimeError):
    pass


class UnsupportedNative(GalaxyError):
    pass


@dataclass
class Type:
    name: str
    dims: tuple = ()


def coerce(value,typ):
    # Keep unresolved catalog values tainted; do not invent a numeric default.
    if isinstance(value,(int,float,bool)):
        if typ=='fixed':return float(value)
        if typ=='int':return math.trunc(value)
        if typ=='bool':return bool(value)
    return value


class Array:
    def __init__(self, size, factory, element_type=None, default=None):
        self.size, self.factory, self.data = size, factory, {}
        self.element_type=element_type
        self._default=default

    def __deepcopy__(self, memo):
        result=Array(self.size,self.factory,self.element_type)
        memo[id(self)]=result
        if self._default is not None:
            owner,typ,local=self._default
            owner=memo.get(id(owner),owner)
            local=copy.deepcopy(local,memo)
            result._default=(owner,typ,local)
            result.factory=lambda:owner.default(typ,local)
        result.data=copy.deepcopy(self.data,memo)
        return result

    def __getitem__(self, key):
        if not isinstance(key, int) or not 0 <= key < self.size:
            raise GalaxyError('Array index {} outside [0,{})'.format(key, self.size))
        if key not in self.data:
            setitem(self.data,key,self.factory())
        return self.data[key]

    def __setitem__(self, key, value):
        if not isinstance(key, int) or not 0 <= key < self.size:
            raise GalaxyError('Array index {} outside [0,{})'.format(key, self.size))
        setitem(self.data,key,coerce(value,self.element_type))


class Record:
    def __init__(self, fields, types=None):
        self.fields = fields
        self.types=types or {}

    def __getitem__(self, name):
        return self.fields[name]

    def __setitem__(self, name, value):
        if name not in self.fields:
            raise GalaxyError('Unknown struct field ' + name)
        setitem(self.fields,name,coerce(value,self.types.get(name)))


TOKEN = re.compile(r'\s+|//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)|[^\W\d]\w*|<<=|>>=|==|!=|<=|>=|&&|\|\||\+\+|--|\+=|-=|\*=|/=|%=|<<|>>|&=|\|=|\^=|[{}()\[\];,.?:+*/%<>=!~&|^\-]')


def tokenize(text):
    pos = 0
    for m in TOKEN.finditer(text):
        if m.start() != pos:
            raise GalaxyError('Unrecognized syntax: ' + repr(text[pos:pos+80]))
        pos = m.end()
        token = m.group()
        if not token.isspace() and not token.startswith(('//', '/*')):
            yield token
    if text[pos:].strip():
        raise GalaxyError('Unrecognized syntax: ' + text[pos:pos+80])


PRIORITY = {'||': 1, '&&': 2, '|': 3, '^': 4, '&': 5, '==': 6, '!=': 6,
            '<': 7, '>': 7, '<=': 7, '>=': 7, '<<': 8, '>>': 8,
            '+': 9, '-': 9, '*': 10, '/': 10, '%': 10}


class Parser:
    def __init__(self, tokens, types):
        self.tokens, self.pos, self.types = list(tokens), 0, types

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else '<EOF>'

    def pop(self, expected=None):
        t = self.peek()
        if expected is not None and t != expected:
            raise GalaxyError('Expected {}, got {} near {}'.format(expected, t, self.tokens[max(0,self.pos-8):self.pos+8]))
        self.pos += 1
        return t

    def type(self):
        if self.peek() == 'const':
            self.pop()
        name, dims = self.pop(), []
        if name in ('structref', 'arrayref', 'funcref'):
            self.pop('<')
            name = self.pop()
            self.pop('>')
        while self.peek() == '[':
            self.pop()
            dims.append(self.expr())
            self.pop(']')
        return Type(name, tuple(dims))

    def declaration(self):
        typ, name = self.type(), self.pop()
        value = None
        if self.peek() == '=':
            self.pop()
            value = self.expr()
        self.pop(';')
        return ('decl', typ, name, value)

    def expr(self, minimum=0):
        token = self.pop()
        if token in ('!', '-', '+', '~'):
            left = ('unary', token, self.expr(11))
        elif token == '(':
            left = self.expr()
            self.pop(')')
        elif token.startswith('"'):
            left = ('literal', ast.literal_eval(token))
        elif token[0].isdigit():
            left = ('literal', float(token) if '.' in token or ('e' in token.lower() and not token.lower().startswith('0x')) else int(token, 16 if token.lower().startswith('0x') else 10))
        elif token in ('true', 'false', 'null'):
            left = ('literal', {'true': True, 'false': False, 'null': None}[token])
        elif re.fullmatch(r'[^\W\d]\w*', token):
            left = ('var', token)
        else:
            raise GalaxyError('Invalid expression token: ' + token)
        while True:
            token = self.peek()
            if token == '(':
                self.pop()
                args = []
                while self.peek() != ')':
                    args.append(self.expr())
                    if self.peek() != ',':
                        break
                    self.pop()
                self.pop(')')
                left = ('call', left, args)
            elif token == '[':
                self.pop()
                key = self.expr()
                self.pop(']')
                left = ('index', left, key)
            elif token == '.':
                self.pop()
                left = ('field', left, self.pop())
            elif token in PRIORITY and PRIORITY[token] >= minimum:
                self.pop()
                left = ('binary', token, left, self.expr(PRIORITY[token]+1))
            else:
                break
        return left

    def simple(self, ending=';'):
        if self.peek() == ending:
            self.pop()
            return ('block', [])
        left = self.expr()
        if self.peek() in ('=', '+=', '-=', '*=', '/=', '%=', '|=', '&=', '^=', '<<=', '>>='):
            op = self.pop()
            node = ('assign', left, op, self.expr())
        elif self.peek() in ('++', '--'):
            node = ('assign', left, '+=' if self.pop() == '++' else '-=', ('literal', 1))
        else:
            node = ('expr', left)
        self.pop(ending)
        return node

    def statement(self):
        t = self.peek()
        if t == '{':
            self.pop()
            block = []
            while self.peek() != '}':
                if self.peek() == '<EOF>':
                    raise GalaxyError('Unclosed block')
                block.append(self.statement())
            self.pop()
            return ('block', block)
        if t == 'if':
            self.pop(); self.pop('(')
            cond = self.expr(); self.pop(')')
            yes, no = self.statement(), None
            if self.peek() == 'else':
                self.pop(); no = self.statement()
            return ('if', cond, yes, no)
        if t == 'while':
            self.pop(); self.pop('(')
            cond = self.expr(); self.pop(')')
            return ('while', cond, self.statement())
        if t == 'do':
            self.pop(); body = self.statement()
            self.pop('while'); self.pop('(')
            cond = self.expr(); self.pop(')'); self.pop(';')
            return ('do', cond, body)
        if t == 'for':
            self.pop(); self.pop('(')
            init = self.declaration() if self.peek() in self.types else self.simple()
            cond = ('literal', True) if self.peek() == ';' else self.expr()
            self.pop(';')
            incr = self.simple(')')
            return ('for', init, cond, incr, self.statement())
        if t == 'return':
            self.pop()
            value = ('literal', None) if self.peek() == ';' else self.expr()
            self.pop(';')
            return ('return', value)
        if t in ('break', 'continue'):
            self.pop(); self.pop(';')
            return (t,)
        if t == 'const' or t in self.types:
            return self.declaration()
        return self.simple()


class Return(Exception):
    def __init__(self, value):
        self.value = value


class Break(Exception):
    pass


class Continue(Exception):
    pass


BUILTIN_TYPES = set('void int fixed bool string text trigger playergroup unitgroup point region unit timer sound color actor bank order abilcmd aifilter unitfilter wave waveinfo marker camera transmission portrait doodad revealer effect historyitem generichandle dialogcontrol bitmask'.split())


class Program:
    """Immutable parsed map, shareable by many independent environments."""
    def __init__(self, path):
        self.path = str(path)
        self.source = Path(path).read_text(encoding='utf-8-sig')
        tokens = list(tokenize(self.source))
        # All struct names must be known before parsing their fields.
        self.types = BUILTIN_TYPES | {tokens[i+1] for i,t in enumerate(tokens) if t == 'struct'}
        self.structs, self.globals, self.functions, self.cache = {}, [], {}, {}
        self.expressions = {}
        p = Parser(tokens, self.types)
        while p.peek() != '<EOF>':
            if p.peek() == 'include':
                p.pop(); p.pop()
                continue
            if p.peek() == 'struct':
                p.pop(); name = p.pop(); p.pop('{')
                fields = []
                while p.peek() != '}':
                    fields.append(p.declaration())
                p.pop(); p.pop(';')
                self.structs[name] = fields
                continue
            typ, name = p.type(), p.pop()
            self.types.add(typ.name)
            if p.peek() == '(':
                p.pop(); params = []
                while p.peek() != ')':
                    params.append((p.type(), p.pop()))
                    if p.peek() != ',': break
                    p.pop()
                p.pop(')')
                if p.peek() == ';':
                    p.pop()
                    continue
                start, depth = p.pos, 0
                p.pop('{'); depth = 1
                while depth:
                    t = p.pop()
                    if t == '<EOF>': raise GalaxyError('Unclosed function ' + name)
                    depth += (t == '{') - (t == '}')
                self.functions[name] = (typ, params, tokens[start:p.pos])
            else:
                value = None
                if p.peek() == '=':
                    p.pop(); value = p.expr()
                p.pop(';')
                self.globals.append(('decl', typ, name, value))

    def body(self, name):
        if name not in self.cache:
            self.cache[name] = Parser(self.functions[name][2], self.types).statement()
        return self.cache[name]

    def expression(self, node):
        # Keep the AST alive with the callable: an id must never alias a later
        # temporary expression. Callables receive the VM, never capture state.
        key = id(node)
        if key not in self.expressions:
            self.expressions[key] = (node, self._expression(node))
        return self.expressions[key][1]

    def _expression(self, node):
        kind = node[0]
        if kind == 'literal':
            value = node[1]
            return lambda vm, local: value
        if kind == 'var':
            name = node[1]
            return lambda vm, local: vm.value(name, local)
        if kind == 'call':
            if node[1][0] != 'var':
                def indirect(vm, local):raise GalaxyError('Indirect call unsupported')
                return indirect
            name = node[1][1]
            if name.startswith('TriggerAddEvent') and name != 'TriggerAddEventGeneric' and name not in self.functions:
                return lambda vm, local: None
            args = [self.expression(a) for a in node[2]]
            return lambda vm, local: vm.call(name, *[a(vm, local) for a in args])
        if kind in ('index', 'field'):
            obj = self.expression(node[1])
            if kind == 'field':
                field = node[2]
                return lambda vm, local: obj(vm, local)[field]
            index = self.expression(node[2])
            return lambda vm, local: obj(vm, local)[index(vm, local)]
        if kind == 'unary':
            value = self.expression(node[2])
            op = {'!':operator.not_, '-':operator.neg, '+':operator.pos, '~':operator.invert}[node[1]]
            return lambda vm, local: op(value(vm, local))
        if kind == 'binary':
            left, right = self.expression(node[2]), self.expression(node[3])
            if node[1] == '&&':return lambda vm, local: bool(left(vm, local) and right(vm, local))
            if node[1] == '||':return lambda vm, local: bool(left(vm, local) or right(vm, local))
            op = {'-':operator.sub, '*':operator.mul, '==':operator.eq, '!=':operator.ne,
                  '<':operator.lt, '>':operator.gt, '<=':operator.le, '>=':operator.ge,
                  '&':operator.and_, '|':operator.or_, '^':operator.xor,
                  '<<':operator.lshift, '>>':operator.rshift}.get(node[1])
            if op:return lambda vm, local: op(left(vm, local), right(vm, local))
            # Galaxy string addition and truncating division/remainder retain
            # their strict existing implementations.
            name = node[1]
            return lambda vm, local: vm.binary(name, left(vm, local), right(vm, local))
        def unsupported(vm, local):raise GalaxyError('Unsupported expression ' + str(kind))
        return unsupported


class VM:
    def __init__(self, program, host, budget=5_000_000, compiled=True):
        self.program, self.host = program, host
        self.globals, self.global_types, self.stack = {}, {}, []
        self.budget, self.steps = budget, 0
        self.compiled = compiled
        self.overrides = {}
        self.body_overrides = {}
        self.coverage = set()
        for _,typ,name,expr in program.globals:
            self.global_types[name] = typ
            self.globals[name] = coerce(self.evaluate(expr, {}),typ.name) if expr else self.default(typ, {})

    def default(self, typ, local):
        if typ.dims:
            size = self.evaluate(typ.dims[0], local)
            tail = Type(typ.name, typ.dims[1:])
            return Array(size, lambda: self.default(tail, local),typ.name if len(typ.dims)==1 else None,
                         default=(self,tail,local))
        if typ.name in self.program.structs:
            return Record({d[2]: coerce(self.evaluate(d[3], local),d[1].name) if d[3] else self.default(d[1], local) for d in self.program.structs[typ.name]},
                          {d[2]:d[1].name for d in self.program.structs[typ.name] if not d[1].dims})
        return {'int': 0, 'fixed': 0.0, 'bool': False}.get(typ.name)

    def value(self, name, local):
        if name in local: return local[name]
        if name in self.globals: return self.globals[name]
        return self.host.constant(name)

    @staticmethod
    def binary(op, a, b):
        if op == '+':
            if isinstance(a, str) or isinstance(b, str) or a is None or b is None: return (a or '') + (b or '')
            return a+b
        if op == '-': return a-b
        if op == '*': return a*b
        if op == '/':
            if b == 0: raise GalaxyError('Division by zero')
            return math.trunc(a/b) if isinstance(a, int) and isinstance(b, int) else a/b
        if op == '%': return a-math.trunc(a/b)*b
        if op == '==': return a == b
        if op == '!=': return a != b
        if op == '<': return a < b
        if op == '>': return a > b
        if op == '<=': return a <= b
        if op == '>=': return a >= b
        if op == '&': return a & b
        if op == '|': return a | b
        if op == '^': return a ^ b
        if op == '<<': return a << b
        if op == '>>': return a >> b
        raise GalaxyError('Unsupported operator ' + op)

    def evaluate(self, node, local):
        if self.compiled:return self.program.expression(node)(self, local)
        return self._evaluate(node, local)

    def _evaluate(self, node, local):
        kind = node[0]
        if kind == 'literal': return node[1]
        if kind == 'var': return self.value(node[1], local)
        if kind == 'call':
            if node[1][0] != 'var': raise GalaxyError('Indirect call unsupported')
            if (node[1][1].startswith('TriggerAddEvent') and node[1][1]!='TriggerAddEventGeneric'
                    and node[1][1] not in self.program.functions):
                # Skip native engine event subscriptions only. Map-defined
                # TriggerAddEvent_Hero* functions populate gameplay dispatch
                # tables and must execute like any other source function.
                return None
            return self.call(node[1][1], *[self.evaluate(a, local) for a in node[2]])
        if kind in ('index', 'field'):
            obj = self.evaluate(node[1], local)
            key = self.evaluate(node[2], local) if kind == 'index' else node[2]
            return obj[key]
        if kind == 'unary':
            a = self.evaluate(node[2], local)
            if node[1] == '!': return not a
            if node[1] == '-': return -a
            if node[1] == '+': return +a
            return ~a
        if kind == 'binary':
            a = self.evaluate(node[2], local)
            if node[1] == '&&': return bool(a and self.evaluate(node[3], local))
            if node[1] == '||': return bool(a or self.evaluate(node[3], local))
            return self.binary(node[1], a, self.evaluate(node[3], local))
        raise GalaxyError('Unsupported expression ' + str(kind))

    def assign(self, target, value, local):
        if target[0] == 'var':
            name = target[1]
            if name in local: local[name] = coerce(value,local.get('__galaxy_types__',{}).get(name))
            elif name in self.globals: setitem(self.globals,name,coerce(value,self.global_types[name].name))
            else: raise GalaxyError('Assignment to undeclared ' + name)
        else:
            obj = self.evaluate(target[1], local)
            key = self.evaluate(target[2], local) if target[0] == 'index' else target[2]
            obj[key] = value

    def execute(self, node, local):
        self.steps += 1
        if self.steps > self.budget:
            raise GalaxyError('Execution budget exceeded; possible infinite loop')
        kind = node[0]
        if kind == 'block':
            for stmt in node[1]: self.execute(stmt, local)
        elif kind == 'decl':
            local.setdefault('__galaxy_types__',{})[node[2]]=node[1].name
            local[node[2]] = coerce(self.evaluate(node[3], local),node[1].name) if node[3] else self.default(node[1], local)
        elif kind == 'expr': self.evaluate(node[1], local)
        elif kind == 'assign':
            value = self.evaluate(node[3], local)
            if node[2] != '=': value = self.binary(node[2][:-1], self.evaluate(node[1], local), value)
            self.assign(node[1], value, local)
        elif kind == 'if':
            branch = node[2] if self.evaluate(node[1], local) else node[3]
            if branch: self.execute(branch, local)
        elif kind in ('for', 'while', 'do'):
            if kind == 'for':
                self.execute(node[1], local)
                cond, body, incr = node[2], node[4], node[3]
            else: cond, body, incr = node[1], node[2], None
            first = kind == 'do'
            while first or self.evaluate(cond, local):
                first = False
                try: self.execute(body, local)
                except Break: break
                except Continue: pass
                if incr: self.execute(incr, local)
        elif kind == 'return': raise Return(self.evaluate(node[1], local))
        elif kind == 'break': raise Break()
        elif kind == 'continue': raise Continue()
        else: raise GalaxyError('Unsupported statement ' + kind)

    def call(self, name, *args):
        if not self.stack: self.steps = 0
        if name in self.overrides: return self.overrides[name](*args)
        if name not in self.program.functions: return self.host.call(name, *args)
        self.coverage.add(name)
        result_type,params,_ = self.program.functions[name]
        if len(args) != len(params): raise GalaxyError('Wrong argument count for ' + name)
        local = {p[1]: coerce(v,p[0].name) for p,v in zip(params,args)}
        local['__galaxy_types__']={p[1]:p[0].name for p in params}
        self.stack.append(name)
        try:
            body = self.body_overrides.get(name)
            self.execute(body if body is not None else self.program.body(name), local)
        except Return as ret:
            return coerce(ret.value,result_type.name)
        except (GalaxyError, KeyError, TypeError, IndexError, ValueError) as exc:
            if not hasattr(exc, 'galaxy_stack'):
                exc.galaxy_stack = list(self.stack)
            raise
        finally:
            self.stack.pop()
