"""Escribe lib/imagen/*.osir a partir de lib/imagen/fuente/*.osc.

    python3 scripts/genera_imagen.py             # comprueba que los .osir son los que salen de las fuentes
    python3 scripts/genera_imagen.py --escribe

Abrir una imagen son muchos bucles con diez o quince valores que cambian a la vez, y en OSIR cada valor y cada testigo de memoria lleva su nombre y
hay que pasarlo de vuelta en vuelta. Las fuentes están en un lenguaje corto con variables que se reasignan, y aquí se traducen: nada se optimiza ni
se adivina, y lo que hace cada función se ve igual en los dos lados.

    fn nombre(x: [u8], n, y: mut [u8; 64], v: i32) -> u64, bool inline { ... }     sin tipo, u64; `mut`, que se escribe; `; 64`, lo que mide
    a = 1    b: i32 = 0    a += 2    x, y = f(z)    t[i] = v                      los enteros dan la vuelta al pasarse
    v = new [i32; n]    c = bytes [1, 2, 3]    o = y[a..+n]                       memoria nueva, unos bytes fijos y un trozo
    if c { } else { }    for i in a..b { }    while c max n { }    do { } while c
    split y at k as a, b { }                                                       dos trozos que se escriben a la vez
    c ? a : b    a && b    a || b                                                  solo se calcula lo que toca si lee memoria o llama
    group P = a, b: u32      fn f(@P)                                              parámetros que van siempre juntos
    return a, b                                                                    solo al final

`&`, `|` y `^` atan más que las comparaciones, y `<<` y `>>` más que ellos.
"""
import os
import re
import sys

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib", "imagen")
FICHEROS = ["comun", "sencillos", "inflate", "png", "jpeg", "webp_tablas", "webp", "vp8", "jp2", "tiff", "abre"]

TOK = re.compile(r'''(?P<com>//[^\n]*)|(?P<ws>[ \t\r]+)|(?P<nl>\n)|(?P<num>0x[0-9a-fA-F_]+|\d[\d_]*\.\d+|\d[\d_]*)|(?P<id>[A-Za-z_]\w*)|(?P<gr>@\w+)|(?P<str>"(?:[^"\\]|\\.)*")|(?P<op>\.\.\+|\.\.|->|<<=|>>=|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|\|=|&=|\^=|[-+*/%&|^!<>=?:,;(){}\[\]~])''')
INT = {'u8': 8, 'u16': 16, 'u32': 32, 'u64': 64, 'i8': 8, 'i16': 16, 'i32': 32, 'i64': 64}
def ty(t): return t if t == 'bool' else f'{t}<ieee754>' if t in ('f32', 'f64') else f'{t}<wrap>'
class E(Exception): pass

GR = {}
class Lex:
    def __init__(s, src, f):
        s.t = []; s.i = 0; ln = 1; p = 0
        while p < len(src):
            m = TOK.match(src, p)
            if not m: raise E(f'{f}:{ln}: no entiendo {src[p:p+20]!r}')
            k = m.lastgroup; v = m.group()
            if k == 'nl': ln += 1
            elif k == 'com': s.t.append(('com', v[2:].strip(), f'{f}:{ln}'))
            elif k == 'gr':
                if s.t and s.t[-1][1] == 'group': s.t.append(('id', v[1:], f'{f}:{ln}'))
                else:
                    if v[1:] not in GR: raise E(f'{f}:{ln}: no conozco el grupo {v}')
                    for j, x in enumerate(GR[v[1:]]): s.t += ([('op', ',', f'{f}:{ln}')] if j else []) + [('op' if y == ':' else 'id', y, f'{f}:{ln}') for y in re.findall(r'\w+|:', x)]
            elif k != 'ws': s.t.append((k, v, f'{f}:{ln}'))
            p = m.end()
        s.t.append(('eof', '', f'{f}:{ln}'))
    def skip(s):
        while s.t[s.i][0] == 'com': s.i += 1
    def peek(s, n=0):
        s.skip(); return s.t[s.i + n]
    def pop(s):
        s.skip(); s.i += 1; return s.t[s.i - 1]
    def at(s, v): return s.peek()[1] == v and s.peek()[0] in ('op', 'id')
    def ac(s, v):
        if s.at(v): s.pop(); return True
        return False
    def ex(s, v):
        t = s.pop()
        if t[1] != v: raise E(f'{t[2]}: esperaba {v!r} y hay {t[1]!r}')
    def ident(s):
        t = s.pop()
        if t[0] != 'id': raise E(f'{t[2]}: esperaba un nombre y hay {t[1]!r}')
        return t[1]
    def com(s):
        r = []
        while s.t[s.i][0] == 'com': r.append(s.t[s.i][1]); s.i += 1
        return r

PREC = [['||'], ['&&'], ['==', '!=', '<', '<=', '>', '>='], ['|'], ['^'], ['&'], ['<<', '>>'], ['+', '-'], ['*', '/', '%']]
class P:
    def __init__(s, lx): s.l = lx
    def expr(s):
        c = s.bin(0)
        if s.l.ac('?'):
            a = s.expr(); s.l.ex(':'); b = s.expr(); return ('sel', c, a, b)
        return c
    def bin(s, n):
        if n == len(PREC): return s.un()
        a = s.bin(n + 1)
        while s.l.peek()[0] == 'op' and s.l.peek()[1] in PREC[n]:
            w = s.l.peek()[2]; o = s.l.pop()[1]; b = s.bin(n + 1); a = ('bin', o, a, b, w)
        return a
    def un(s):
        if s.l.ac('-'): return ('neg', s.un())
        if s.l.ac('!'): return ('not', s.un())
        return s.prim()
    def prim(s):
        k, v, w = s.l.pop()
        if k == 'num': return ('num', float(v) if '.' in v else int(v.replace('_', ''), 0))
        if v == '(':
            e = s.expr(); s.l.ex(')'); return e
        if k != 'id': raise E(f'{w}: aquí no va {v!r}')
        if v in ('true', 'false'): return ('bool', v == 'true')
        if s.l.ac('('):
            a = []
            while not s.l.ac(')'):
                a.append(s.expr())
                if not s.l.at(')'): s.l.ex(',')
            return ('call', v, a, w)
        if s.l.ac('['):
            i = s.expr()
            if s.l.ac('..+'):
                n = s.expr(); s.l.ex(']'); return ('sub', v, i, n, w)
            s.l.ex(']'); return ('ix', v, i, w)
        return ('var', v, w)
    def block(s):
        s.l.ex('{'); r = []
        while True:
            for c in s.l.com(): r.append(('com', c))
            if s.l.ac('}'): return r
            r.append(s.stmt())
    def stmt(s):
        l = s.l; w = l.peek()[2]
        if l.ac('if'):
            c = s.expr(); a = s.block(); b = []
            if l.ac('else'): b = [s.stmt()] if l.at('if') else s.block()
            return ('if', c, a, b, w)
        if l.ac('while'):
            c = s.expr(); m = None
            if l.ac('max'): m = s.expr()
            return ('while', c, m, s.block(), w)
        if l.ac('do'):
            m = None
            if l.ac('max'): m = s.expr()
            b = s.block(); l.ex('while'); return ('do', s.expr(), m, b, w)
        if l.ac('for'):
            i = l.ident(); l.ex('in'); a = s.bin(3); l.ex('..'); b = s.bin(3); return ('for', i, a, b, s.block(), w)
        if l.ac('return'):
            r = []
            if not l.at('}'):
                r = [s.expr()]
                while l.ac(','): r.append(s.expr())
            return ('return', r, w)
        if l.ac('split'):
            y = l.ident(); l.ex('at'); k = s.expr(); l.ex('as'); a = l.ident(); l.ex(','); b = l.ident(); return ('split', y, k, s.block(), a, b, w)
        n = l.ident()
        if l.ac('('):
            l.i -= 2; l.skip(); e = s.prim(); return ('eff', e, w)
        if l.ac('['):
            i = s.expr(); l.ex(']'); o = l.pop()[1]; e = s.expr()
            if o != '=': e = ('bin', o[:-1], ('ix', n, i, w), e, w)
            return ('store', n, i, e, w)
        ns = [n]
        while l.ac(','): ns.append(l.ident())
        t = None
        if len(ns) == 1 and l.ac(':'): t = l.ident()
        o = l.pop()[1]
        if o not in ('=', '+=', '-=', '*=', '|=', '&=', '^=', '<<=', '>>='): raise E(f'{w}: asignación rara {o!r}')
        if o != '=': return ('set', ns, None, ('bin', o[:-1], ('var', n, w), s.expr(), w), w)
        if l.ac('new'):
            l.ex('['); t = l.ident(); l.ex(';'); e = s.expr(); l.ex(']'); return ('new', n, t, e, w)
        if l.ac('bytes'):
            l.ex('['); v = []
            while not l.ac(']'):
                v.append(int(l.pop()[1], 0)); l.ac(',')
            return ('bytes', n, v, w)
        return ('set', ns, t, s.expr(), w)

def parse(files):
    fns = []; consts = {}
    for f in files:
        for m in re.finditer(r'^group (\w+) = (.*)$', open(f).read(), re.M): GR[m[1]] = [x.strip() for x in m[2].split(',')]
        l = Lex(re.sub(r'^group .*$', '', open(f).read(), flags=re.M), f.split('/')[-1]); p = P(l); pend = []
        while True:
            c = l.com(); pend += c
            k, v, w = l.peek()
            if k == 'eof': break
            if l.ac('const'):
                n = l.ident(); l.ex('='); e = p.expr(); consts[n] = e; pend = []; continue
            l.ex('fn'); n = l.ident(); l.ex('('); ps = []
            while not l.ac(')'):
                a = l.ident(); t = ('val', 'u64')
                if l.ac(':'):
                    m = 'shr'
                    if l.ac('mut'): m = 'mut'
                    if l.ac('['):
                        e = l.ident(); z = None
                        if l.ac(';'): z = p.expr()
                        l.ex(']'); t = ('arr', m, e, z)
                    else: t = ('val', l.ident())
                ps.append((a, t)); 
                if not l.at(')'): l.ex(',')
            rs = []
            if l.ac('->'):
                rs = [l.ident()]
                while l.ac(','): rs.append(l.ident())
            inl = l.ac('inline'); b = p.block()
            fns.append(dict(n=n, ps=ps, rs=rs, inl=inl, b=b, com=pend, w=w, f=f)); pend = []
    return fns, consts

LET = 'ABCDEFGHIJKLMNOPQRSTUVXYZ'
class Gen:
    def __init__(s, fns, consts):
        s.fns = {f['n']: f for f in fns}; s.c = consts; s.lst = fns; s.need = {}
        for f in fns: s.need[f['n']] = s.own_world(f['b'])
        ch = True
        while ch:
            ch = False
            for f in fns:
                if not s.need[f['n']] and any(s.need.get(c) for c in s.calls(f['b'])): s.need[f['n']] = ch = True
    def own_world(s, b): return any(x[0] in ('new', 'bytes') or (x[0] == 'if' and (s.own_world(x[2]) or s.own_world(x[3]))) or (x[0] in ('while', 'do', 'split') and s.own_world(x[3])) or (x[0] == 'for' and s.own_world(x[4])) for x in b)
    def calls(s, x):
        if isinstance(x, tuple) and x and x[0] == 'call': yield x[1]
        if isinstance(x, (list, tuple)):
            for y in x: yield from s.calls(y)
    def const(s, e):
        k = e[0]
        if k == 'num': return e[1]
        if k == 'var' and e[1] in s.c: return s.const(s.c[e[1]])
        if k == 'bin':
            a, b = s.const(e[2]), s.const(e[3])
            if a is None or b is None or not isinstance(a, int) or not isinstance(b, int): return None
            try: return {'+': lambda: a + b, '-': lambda: a - b, '*': lambda: a * b, '/': lambda: a // b, '%': lambda: a % b, '<<': lambda: a << b, '>>': lambda: a >> b, '&': lambda: a & b, '|': lambda: a | b, '^': lambda: a ^ b}.get(e[1], lambda: None)()
            except ZeroDivisionError: return None
        if k == 'neg':
            a = s.const(e[1]); return None if a is None else -a
        return None
    # --- una función
    def fn(s, f):
        s.o = []; s.ind = 1; s.cnt = {}; s.tmp = 0; s.reg = 0; s.w = f['w']; s.fnn = f['n']
        env = {}; regs = []; par = []; where = []; toks = []
        for n, t in f['ps']:
            s.cnt[n] = 0
            if t[0] == 'val': env[n] = ('val', n, t[1]); par.append(f'{n}: {ty(t[1])}')
            else:
                r = LET[len(regs)]; regs.append(r); env[n] = ('arr', n, t[2], r, t[1], n)
                par.append(f'{n}: slice<{r}, {t[1]}, {ty(t[2])}>')
                if t[3] is not None: where.append(f'len({n}) == {s.const(t[3])}')
                if t[1] == 'mut': toks.append((n, r))
        s.regs = regs
        for n, r in toks: env['#' + n] = ('tok', f's_{n}', r); par.append(f's_{n}: st<{r}>'); s.cnt[f's_{n}'] = 0
        world = s.need[f['n']]
        if world: env['#w'] = ('tok', 'mundo', 'world'); par.append('mundo: st<world>'); s.cnt['mundo'] = 0
        m = [r for _, r in toks]; ro = [r for r in regs if r not in m]
        if m and len(regs) > 1: where[:0] = [f"disjoint({', '.join(regs)})"] if len(ro) < 2 else ([f"disjoint({', '.join(m)})"] if len(m) > 1 else []) + [f'disjoint({a}, {b})' for a in ro for b in m]
        rn = [f'r{i}: {ty(t)}' if len(f['rs']) > 1 else f'r: {ty(t)}' for i, t in enumerate(f['rs'])]
        rn += [f"s_{n}': st<{r}>" for n, r in toks] + (["mundo': st<world>"] if world else [])
        if f['inl']: s.line('hint.inline()')
        b = f['b']; rets = []
        if b and b[-1][0] == 'return': rets = b[-1][1]; b = b[:-1]
        if len(rets) != len(f['rs']): raise E(f"{f['w']}: {f['n']} devuelve {len(rets)} valores y declara {len(f['rs'])}")
        loc = []
        s.body(b, env, loc)
        s.w = f['w']
        vals = [s.val(e, env, t)[0] for e, t in zip(rets, f['rs'])]
        s.close(env, loc)
        vals += [env['#' + n][1] for n, r in toks] + ([env['#w'][1]] if world else [])
        s.line(f"return ({', '.join(vals)})")
        com = ''.join(f'; {c}'.rstrip() + '\n' for c in f['com'])
        g = f"<{', '.join(regs)}>" if regs else ''
        head = f"{com}fn {f['n']}{g}({', '.join(par)}) -> ({', '.join(rn)})\n" + (f"where {', '.join(where)}\n" if where else '')
        return head + '{\n' + '\n'.join(s.o) + '\n}\n'
    def close(s, env, loc):
        for n, r in loc:
            x = s.new('mundo'); s.line(f"{x} = region.escape({r} -> world, {env['#' + n][1]}, {env['#w'][1]})"); env['#w'] = ('tok', x, 'world')
    def line(s, t): s.o.append('  ' * s.ind + t)
    def new(s, base):
        base = base.lstrip('#'); k = s.cnt.get(base)
        s.cnt[base] = 0 if k is None else k + 1
        return f'%{base}' if k is None else f'%{base}_{k + 1}'
    def t(s, e):
        s.tmp += 1; x = f'%_t{s.tmp}'; s.line(f'{x} = {e}'); return x
    def err(s, m): raise E(f'{s.w}: {m} (en {s.fnn})')
    def lit(s, v, t):
        if t in ('f32', 'f64'):
            r = repr(float(v)); r = f'{float(v):.20f}'.rstrip('0') if 'e' in r else r
            return f"{r + '0' if r.endswith('.') else r}:{ty(t)}"
        if isinstance(v, float): s.err('decimal en un entero')
        if t not in INT: s.err(f'un número donde va {t}')
        b = INT[t]
        if t[0] == 'i' and v < 0: return s.t(f"{t}.sub<wrap>(0:{ty(t)}, {-v}:{ty(t)})")
        if not (0 <= v < (1 << (b - (t[0] == 'i')))):
            if t[0] == 'u' and v < 0: v &= (1 << b) - 1
            else: s.err(f'{v} no cabe en {t}')
        return f'{v}:{ty(t)}'
    def heavy(s, e):
        if not isinstance(e, tuple): return isinstance(e, list) and any(s.heavy(x) for x in e)
        if e[0] == 'ix': return True
        if e[0] == 'call' and e[1] in s.fns: return True
        if e[0] == 'bin' and e[1] in '/%' and s.const(e[3]) is None: return True
        return any(s.heavy(x) for x in e[1:])
    def typ(s, e, env):
        """El tipo de una expresión sin generar nada; None si es un número suelto."""
        k = e[0]
        if k == 'num': return 'f32?' if isinstance(e[1], float) else None
        if k == 'bool' or k == 'not': return 'bool'
        if k == 'var':
            if e[1] in s.c: return None
            v = env.get(e[1]);
            if not v: s.w = e[2]; s.err(f'no conozco {e[1]}')
            return v[2]
        if k == 'ix':
            v = env.get(e[1])
            if not v: s.w = e[3]; s.err(f'no conozco {e[1]}')
            return v[2]
        if k == 'neg': return s.typ(e[1], env)
        if k == 'bin':
            if e[1] in ('==', '!=', '<', '<=', '>', '>=', '&&', '||'): return 'bool'
            a = s.typ(e[2], env)
            return a if a or e[1] in ('<<', '>>') else s.typ(e[3], env)
        if k == 'sel': return s.typ(e[2], env) or s.typ(e[3], env)
        if k == 'call':
            n = e[1]
            if n in INT or n in ('f32', 'f64', 'bool'): return n
            if n == 'len': return 'u64'
            if n in ('min', 'max', 'clz', 'ctz', 'abs', 'popcount', 'floor', 'sqrt'): return next((x for x in (s.typ(a, env) for a in e[2]) if x), None)
            if n in s.fns: return s.fns[n]['rs'][0]
            s.w = e[3]; s.err(f'no conozco la función {n}')
        s.err(f'tipo de {e[0]}')
    def val(s, e, env, want=None):
        c = s.const(e)
        if c is not None: return s.lit(c, want or 'u64'), want or 'u64'
        k = e[0]
        if k == 'bool': return ('true' if e[1] else 'false'), 'bool'
        if k == 'var':
            v = env.get(e[1])
            if not v: s.w = e[2]; s.err(f'no conozco {e[1]}')
            if v[0] != 'val': s.w = e[2]; s.err(f'{e[1]} no es un número')
            r = v[1], v[2]
        elif k == 'ix': s.w = e[3]; r = s.load(e, env)
        elif k == 'neg':
            t = s.typ(e[1], env) or want or 'i64'; a, t = s.val(e[1], env, t)
            r = (s.t(f'{t}.neg<ieee754>({a})') if t[0] == 'f' else s.t(f'{t}.sub<wrap>(0:{ty(t)}, {a})')), t
        elif k == 'not': r = s.t(f"bool.not({s.val(e[1], env, 'bool')[0]})"), 'bool'
        elif k == 'sel':
            t = s.typ(e, env) or want or 'u64'
            if s.heavy(e[2]) or s.heavy(e[3]):
                r = s.lazy(e[1], e[2], e[3], env, t), t
            else:
                c0, _ = s.val(e[1], env, 'bool'); a, _ = s.val(e[2], env, t); b, _ = s.val(e[3], env, t)
                r = s.t(f'select({c0}, {a}, {b})'), t
        elif k == 'bin':
            s.w = e[4]; o = e[1]
            if o in ('&&', '||'):
                if s.heavy(e[3]):
                    r = (s.lazy(e[2], e[3], ('bool', False), env, 'bool') if o == '&&' else s.lazy(e[2], ('bool', True), e[3], env, 'bool')), 'bool'
                else:
                    a, _ = s.val(e[2], env, 'bool'); b, _ = s.val(e[3], env, 'bool')
                    r = s.t(f"bool.{'and' if o == '&&' else 'or'}({a}, {b})"), 'bool'
            else:
                cmp = {'==': 'eq', '!=': 'ne', '<': 'lt', '<=': 'le', '>': 'gt', '>=': 'ge'}
                ta, tb = s.typ(e[2], env), s.typ(e[3], env)
                if ta == 'f32?': ta = None if tb not in ('f32', 'f64') else tb
                if tb == 'f32?': tb = ta
                t = ta or tb or (want if o not in cmp else None) or 'u64'
                if o in ('<<', '>>'): t = ta or want or 'u64'; tb = tb if tb and tb != t else t
                a, ta2 = s.val(e[2], env, t)
                if o in ('<<', '>>') and tb != t:
                    b, tb2 = s.val(e[3], env, tb); b = s.t(f'cast<{ty(t)}>({b})')
                else:
                    b, tb2 = s.val(e[3], env, t)
                    if ta2 != tb2: s.err(f'tipos distintos en {o}: {ta2} y {tb2}')
                m = 'ieee754' if t[0] == 'f' else 'wrap'
                if t == 'bool':
                    q = {'&': 'and', '|': 'or', '^': 'xor', '==': 'eq', '!=': 'ne'}[o]
                    if o == '==': r = s.t(f"bool.not({s.t(f'bool.xor({a}, {b})')})"), 'bool'
                    elif o == '!=': r = s.t(f'bool.xor({a}, {b})'), 'bool'
                    else: r = s.t(f'bool.{q}({a}, {b})'), 'bool'
                elif o in cmp: r = s.t(f'{t}.{cmp[o]}({a}, {b})'), 'bool'
                elif o in '&|^': r = s.t(f"{t}.{ {'&': 'and', '|': 'or', '^': 'xor'}[o]}({a}, {b})"), t
                else: r = s.t(f"{t}.{ {'+': 'add', '-': 'sub', '*': 'mul', '/': 'div', '%': 'rem', '<<': 'shl', '>>': 'shr'}[o]}<{m}>({a}, {b})"), t
        elif k == 'call':
            s.w = e[3]; n = e[1]; a = e[2]
            if n in INT or n in ('f32', 'f64'):
                t0 = s.typ(a[0], env); x, t0 = s.val(a[0], env, t0 or n); r = (x if t0 == n else s.t(f'cast<{ty(n)}>({x})')), n
            elif n == 'len': r = s.t(f'slice.len({s.arr(a[0][1], env)[1]})'), 'u64'
            elif n in ('min', 'max'):
                t = s.typ(e, env) or want or 'u64'; x, _ = s.val(a[0], env, t); y, t2 = s.val(a[1], env, t)
                if t2 != t: s.err(f'tipos distintos en {n}: {t}, {t2}')
                r = s.t(f"{t}.{n}{'<ieee754>' if t[0] == 'f' else ''}({x}, {y})"), t
            elif n in ('clz', 'ctz', 'popcount', 'abs', 'floor', 'sqrt'):
                x, t = s.val(a[0], env); q = '' if n in ('clz', 'ctz', 'popcount') else '<ieee754>' if t[0] == 'f' else '<wrap>'
                r = s.t(f'{t}.{n}{q}({x})'), t
            else:
                v = s.call(e, env)
                if len(v) != 1: s.err(f'{n} da {len(v)} valores')
                r = v[0]
        else: s.err(f'expresión {k}')
        if want and r[1] != want: s.err(f'esperaba {want} y es {r[1]}: {e[:3]}')
        return r
    def arr(s, n, env):
        v = env.get(n)
        if not v or v[0] != 'arr': s.err(f'{n} no es un trozo de memoria')
        return v
    def load(s, e, env):
        v = s.arr(e[1], env); i, _ = s.val(e[2], env, 'u64')
        if v[4] == 'shr': return f'{v[1]}[{i}]', v[2]
        k = '#' + v[5]; s.tmp += 1; x = f'%_t{s.tmp}'; tk = s.new('s_' + v[5])
        s.line(f'({x}, {tk}) = load<{v[3]}>({v[1]}, {i}, {env[k][1]})'); env[k] = ('tok', tk, v[3])
        return x, v[2]
    def subs(s, e, env):
        v = s.arr(e[1], env); a, _ = s.val(e[2], env, 'u64'); n, _ = s.val(e[3], env, 'u64')
        return (v[0], s.t(f'slice.sub({v[1]}, {a}, {n})')) + v[2:]
    def call(s, e, env):
        _, n, a, w = e; s.w = w; f = s.fns.get(n)
        if not f: s.err(f'no conozco la función {n}')
        if len(a) != len(f['ps']): s.err(f"{n} pide {len(f['ps'])} argumentos y van {len(a)}")
        args = []; regs = []; muts = []; lend = []
        for x, (pn, t) in zip(a, f['ps']):
            if t[0] == 'val': args.append(s.val(x, env, t[1])[0]); continue
            v = s.subs(x, env) if x[0] == 'sub' else s.arr(x[1], env)
            if v[2] != t[2]: s.err(f'{n}: {pn} es de {t[2]} y va {v[2]}')
            args.append(v[1]); regs.append(v[3])
            if t[1] == 'mut':
                if v[4] != 'mut': s.err(f'{n}: {pn} se escribe y {x[1]} es de solo lectura')
                muts.append(v)
            elif v[4] == 'mut' and v[5] not in lend: lend.append(v[5])
        args += [env['#' + v[5]][1] for v in muts]
        wd = s.need[n]
        if wd: args.append(env['#w'][1])
        ld = f" lend({', '.join(env['#' + x][1] for x in lend)})" if lend else ''
        res = []; outs = []
        for t in f['rs']: s.tmp += 1; x = f'%_t{s.tmp}'; res.append((x, t)); outs.append(x)
        for v in muts: x = s.new('s_' + v[5]); env['#' + v[5]] = ('tok', x, v[3]); outs.append(x)
        if wd: x = s.new('mundo'); env['#w'] = ('tok', x, 'world'); outs.append(x)
        for l in lend: x = s.new('s_' + l); env['#' + l] = ('tok', x, env['#' + l][2]); outs.append(x)
        lhs = outs[0] if len(outs) == 1 else f"({', '.join(outs)})"
        s.line(f"{lhs} = call {n}{'<' + ', '.join(regs) + '>' if regs else ''}({', '.join(args)}){ld}")
        return res
    def lazy(s, c, a, b, env, t):
        r = s.gamma(c, env, lambda en: [s.val(a, en, t)[0]], lambda en: [s.val(b, en, t)[0]], s.touch([('eff', a), ('eff', b)], env), [t]); return r[0]
    # --- qué cambia un bloque
    def touch(s, b, env):
        r = set(); al = {}
        def root(n):
            if n in al: return al[n]
            v = env.get(n); return v[5] if v and v[0] == 'arr' and v[4] == 'mut' else None
        def ex(e):
            if isinstance(e, list):
                for x in e: ex(x)
            if not isinstance(e, tuple) or not e: return
            if e[0] in ('ix', 'sub'):
                q = root(e[1]); 
                if q: r.add('#' + q)
            if e[0] == 'call' and e[1] in s.fns:
                if s.need[e[1]]: r.add('#w')
                for x in e[2]:
                    if x[0] == 'var':
                        q = root(x[1])
                        if q: r.add('#' + q)
            for x in e[1:]: ex(x)
        def go(b):
            for x in b:
                k = x[0]
                if k == 'com': continue
                if k == 'set':
                    ex(x[3])
                    if x[3][0] == 'sub' or (x[3][0] == 'var' and root(x[3][1])): al[x[1][0]] = root(x[3][1])
                    else: r.update(x[1])
                elif k == 'store':
                    ex(x[2]); ex(x[3]); q = root(x[1])
                    if q: r.add('#' + q)
                elif k in ('new', 'bytes'): al[x[1]] = None; r.add('#w'); ex(x[3])
                elif k == 'eff': ex(x[1])
                elif k == 'if': ex(x[1]); go(x[2]); go(x[3])
                elif k in ('while', 'do'): ex(x[1]); ex(x[2]); go(x[3])
                elif k == 'split':
                    ex(x[2]); q = root(x[1]); r.add('#' + str(q)); al[x[4]] = al[x[5]] = q; go(x[3])
                elif k == 'for': ex(x[2]); ex(x[3]); go(x[4])
        go(b)
        return [k for k in env if k in r and env[k][0] in ('val', 'tok')]
    def gamma(s, c, env, fa, fb, ch, ts):
        c0 = s.val(c, env, 'bool')[0] if isinstance(c, tuple) else c
        ch = [k for k in s.touch([], env) + ch if k in env]
        ch = list(dict.fromkeys(ch)); keep = s.o; res = []
        for f in (fa, fb):
            s.o = []; s.ind += 1; en = dict(env); r = f(en); r += [en[k][1] for k in ch]
            s.line(f"yield ({', '.join(r)})" if len(r) != 1 else f'yield {r[0]}'); s.ind -= 1; res.append(s.o)
        s.o = keep; outs = []
        for t in ts: s.tmp += 1; outs.append(f'%_t{s.tmp}')
        n0 = len(outs)
        for k in ch: x = s.new('mundo' if k == '#w' else 's_' + k[1:] if k[0] == '#' else k); env[k] = (env[k][0], x, env[k][2]); outs.append(x)
        if not outs: return []
        lhs = outs[0] if len(outs) == 1 else f"({', '.join(outs)})"
        s.line(f'{lhs} = gamma({c0}, then = {{'); s.o += res[0]; s.line('}, else = {'); s.o += res[1]; s.line('})')
        return outs[:n0]
    def theta(s, mx, env, ch, body):
        """body(en, k) genera el cuerpo y da la condición de seguir."""
        if not ch: s.err('un bucle que no cambia nada')
        base = lambda k: 'mundo' if k == '#w' else 's_' + k[1:] if k[0] == '#' else k
        ini = [env[k][1] for k in ch]; outs = [s.new(base(k)) for k in ch]; ins = [s.new(base(k)) for k in ch]; kn = s.new('k')
        en = dict(env)
        for k, x in zip(ch, ins): en[k] = (env[k][0], x, env[k][2])
        keep = s.o; s.o = []; s.ind += 1; c = body(en, kn); s.line(f"yield (continue = {c}, {', '.join(en[k][1] for k in ch)})"); s.ind -= 1; b = s.o; s.o = keep
        j = lambda v: v[0] if len(v) == 1 else f"({', '.join(v)})"
        s.line(f'{j(outs)} = theta_while(max = {mx}, init = {j(ini)}) |{kn}, {j(ins)}| {{'); s.o += b; s.line('}')
        for k, x in zip(ch, outs): env[k] = (env[k][0], x, env[k][2])
    def scoped(s, b, en):
        loc = []; s.body(b, en, loc); s.close(en, loc)
    def body(s, b, env, loc):
        for x in b:
            k = x[0]
            if k != 'com': s.w = x[-1]
            if k == 'com': s.line(f'; {x[1]}'.rstrip())
            elif k == 'set':
                ns, t, e = x[1], x[2], x[3]
                if e[0] == 'sub': env[ns[0]] = s.subs(e, env); continue
                if len(ns) == 1:
                    old = env.get(ns[0]); w = t or (old[2] if old and old[0] == 'val' else None)
                    if e[0] == 'var' and env.get(e[1], ' ')[0] == 'arr': env[ns[0]] = env[e[1]]; continue
                    n0 = len(s.o); v, tt = s.val(e, env, w)
                    # El último valor recibe el nombre de la variable.
                    if v.startswith('%_t') and s.o and s.o[-1].lstrip().startswith(v + ' = '):
                        nn = s.new(ns[0]); s.o[-1] = s.o[-1].replace(v + ' = ', nn + ' = ', 1); v = nn
                    env[ns[0]] = ('val', v, tt)
                else:
                    if e[0] != 'call': s.err('varios valores solo salen de una función')
                    r = s.call(e, env)
                    if len(r) != len(ns): s.err(f'{e[1]} da {len(r)} valores y se piden {len(ns)}')
                    for n, (v, tt) in zip(ns, r):
                        if n == '_': continue
                        old = env.get(n)
                        if old and old[2] != tt: s.err(f'{n} era {old[2]} y ahora es {tt}')
                        env[n] = ('val', v, tt)
            elif k == 'eff': s.call(x[1], env)
            elif k == 'store':
                v = s.arr(x[1], env); i, _ = s.val(x[2], env, 'u64'); y, _ = s.val(x[3], env, v[2])
                if v[4] != 'mut': s.err(f'{x[1]} es de solo lectura')
                tk = s.new('s_' + v[5]); s.line(f"{tk} = store<{v[3]}>({v[1]}, {i}, {y}, {env['#' + v[5]][1]})"); env['#' + v[5]] = ('tok', tk, v[3])
            elif k in ('new', 'bytes'):
                while True:
                    r = 'T' + LET[s.reg % 25] + (str(s.reg // 25) if s.reg >= 25 else ''); s.reg += 1
                    if r not in s.regs: break
                nm = s.new(x[1]); key = x[1]
                if '#' + key in env: s.err(f'{key} ya existe')
                tk = s.new('s_' + key)
                if k == 'new':
                    n, _ = s.val(x[3], env, 'u64'); s.line(f'({nm}, {tk}) = region.alloc<{r}>({n}, {ty(x[2])})'); env[key] = ('arr', nm, x[2], r, 'mut', key)
                else:
                    t = ''.join(f'\\x{v:02x}' for v in x[2]); s.line(f'({nm}, {tk}) = region.bytes<{r}>("{t}")'); env[key] = ('arr', nm, 'u8', r, 'shr', key)
                env['#' + key] = ('tok', tk, r); loc.append((key, r))
            elif k == 'split':
                v = s.arr(x[1], env); i, _ = s.val(x[2], env, 'u64'); q = '#' + v[5]; rr = []
                for _ in range(2): rr.append(f'P{LET[s.reg % 25]}{s.reg // 25 or ""}'); s.reg += 1
                xs = [s.new(x[4]), s.new(x[5])]; ks = [s.new('s_' + x[4]), s.new('s_' + x[5])]
                s.line(f"({', '.join(xs + ks)}) = region.split<{v[3]} -> {', '.join(rr)}>({v[1]}, {i}, {env[q][1]})")
                en = dict(env); del en[x[1]], en[q]
                for j in (0, 1): en[x[4 + j]] = ('arr', xs[j], v[2], rr[j], 'mut', x[4 + j]); en['#' + x[4 + j]] = ('tok', ks[j], rr[j])
                s.scoped(x[3], en); tk = s.new('s_' + v[5])
                s.line(f"{tk} = region.join<{', '.join(rr)} -> {v[3]}>({en['#' + x[4]][1]}, {en['#' + x[5]][1]})")
                for kk in env:
                    if kk != q and kk in en: env[kk] = en[kk]
                env[q] = ('tok', tk, v[3])
            elif k == 'if':
                s.gamma(x[1], env, lambda en: s.scoped(x[2], en) or [], lambda en: s.scoped(x[3], en) or [], s.touch(x[2] + x[3], env), [])
            elif k == 'for':
                a, _ = s.val(x[2], env, 'u64'); b0, _ = s.val(x[3], env, 'u64')
                if a.startswith('0:'): n = b0
                else: m = s.t(f'u64.max({a}, {b0})'); n = s.t(f'u64.sub<wrap>({m}, {a})')
                def cuerpo(en, kn):
                    if a.startswith('0:'): en[x[1]] = ('val', kn, 'u64')
                    else: q = s.new(x[1]); s.line(f'{q} = u64.add<wrap>({a}, {kn})'); en[x[1]] = ('val', q, 'u64')
                    s.scoped(x[4], en); return 'true'
                en0 = {q: v for q, v in env.items() if q != x[1]}
                ch = [c for c in s.touch(x[4], env) if c != x[1]]
                s.theta(n, env, ch, cuerpo)
            elif k in ('while', 'do'):
                m = s.val(x[2], env, 'u64')[0] if x[2] else f'{1 << 62}:u64<wrap>'
                ch = s.touch(x[3] + [('eff', x[1])], env)
                def cuerpo(en, kn):
                    if k == 'do': s.scoped(x[3], en); return s.val(x[1], en, 'bool')[0]
                    c = s.val(x[1], en, 'bool')[0]
                    s.gamma(c, en, lambda e2: s.scoped(x[3], e2) or [], lambda e2: [], s.touch(x[3], en), [])
                    return c
                s.theta(m, env, ch, cuerpo)
            elif k == 'return': s.err('return solo al final de la función')
            else: s.err(f'sentencia {k}')

def main():
    fuente = lambda n: os.path.join(RAIZ, "fuente", n + ".osc")  # noqa: E731
    try:
        fns, c = parse([fuente(n) for n in FICHEROS])
        g = Gen(fns, c)
        por = {}
        for f in fns:
            por.setdefault(f["f"], []).append(g.fn(f))
    except E as e:
        sys.exit(f"error: {e}")
    mal = []
    for n in FICHEROS:
        texto = f"module osir.imagen.{n} v1\n\n; Generado por scripts/genera_imagen.py a partir de fuente/{n}.osc: los cambios van allí.\n\n" + "\n".join(por[fuente(n)])
        ruta = os.path.join(RAIZ, n + ".osir")
        if "--escribe" in sys.argv[1:]:
            open(ruta, "w").write(texto)
        elif not os.path.exists(ruta) or open(ruta).read() != texto:
            mal.append(n + ".osir")
    if mal:
        sys.exit("No salen de las fuentes: " + ", ".join(mal))
    print(f"lib/imagen: {len(fns)} funciones")


if __name__ == "__main__":
    main()
