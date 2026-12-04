"""Author-macro expansion for extracted LaTeX.

Papers define shorthand macros (\\newcommand{\\dmodel}{d_{\\text{model}}},
\\def\\F{\\mathbb{F}}, \\DeclareMathOperator{\\supp}{supp},
\\let\\ToT=\\Leftrightarrow, \\newcommand{\\cmark}{\\ding{51}}). tagpdf's
tex-AF ships each formula's verbatim source and the pipeline ships each
table's, so those macros reach the extraction's `latex` fields unexpanded,
in display and inline formulas and in table cells alike.

MacroExpander.from_sources reads a paper's build sources into an expander;
expand_document substitutes the collected macros into an extraction document. A
field whose rewrite runs away (a self-feeding definition) reverts to its
original text, its calls tallied as residuals.

Author column types (\\newcolumntype{C}[1]{>{\\centering\\arraybackslash}p{#1}})
are expanded the same way into the column specs of table sources — the spec
argument of \\begin{tabular}, \\begin{tabular*}, \\begin{tabularx},
\\begin{array} and the second argument of \\multicolumn, after the macros,
which may introduce such a spec themselves — following the array package's
own rewrite: a character naming a type is replaced by its body with the
arguments grabbed like a macro's, the replacement rescanned; the standard
letters' arguments are opaque. A self-feeding column type raises.

Table sources are otherwise the paper's own text and stay as written;
formula fields are canonicalized afterwards (tex_formulas).
"""
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from groundtex.schema import Document, FormulaBlock, TableBlock


def strip_comments(src: str) -> str:
    """Drop %-comments from LaTeX source."""
    # A % opens a comment when preceded by an even number of backslashes.
    return re.sub(r"(?m)((?:^|[^\\])(?:\\\\)*)%.*", r"\1", src)


@dataclass(frozen=True)
class _MacroDef:
    """A collected macro or column type: nargs arguments (0 for a plain
    shorthand), default the optional first-argument value when the
    definition carries one, body the replacement text with #1..#n parameter
    markers."""
    nargs: int
    default: str | None
    body: str


def _skip_ws(s: str, i: int) -> int:
    """Index of the first non-whitespace character at/after s[i]."""
    while i < len(s) and s[i].isspace():
        i += 1
    return i


def _escaped(s: str, i: int) -> bool:
    """True when the backslash at s[i] is the tail of a \\\\ control symbol:
    an odd run of backslashes precedes it (0 \\\\d_1 is no call of \\d)."""
    j = i
    while j > 0 and s[j - 1] == "\\":
        j -= 1
    return (i - j) % 2 == 1


def _read_group(s: str, i: int,
                open_c: str = "{", close_c: str = "}") -> tuple[str, int]:
    """s[i] == open_c; return (inner, index-after-close). Honours \\-escapes and
    nesting; on an unbalanced group returns the rest of the string."""
    depth, j = 1, i + 1
    while j < len(s):
        c = s[j]
        if c == "\\" and j + 1 < len(s):
            j += 2
            continue
        if c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    return s[i + 1:j], j


class MacroExpander:
    """Substitutes a paper's collected macros wherever they occur, and its
    collected column types in every column spec. A substituted body is
    rescanned in place, so nested definitions expand and a shorthand for an
    argument-taking macro still grabs the arguments after the call site."""

    def __init__(self, macros: dict[str, _MacroDef],
                 column_types: dict[str, _MacroDef]):
        self._macros = macros
        self._column_types = column_types

    # ---- collection ------------------------------------------------------

    _CONTROL_WORD = re.compile(r"\\[a-zA-Z]+")
    _DEFINING_COMMAND = re.compile(
        r"\\(newcommand\*?|renewcommand\*?|providecommand\*?|def|let"
        r"|DeclareMathOperator\*?)"
        r"(?![a-zA-Z])")

    @classmethod
    def from_sources(cls, build_dir: Path) -> "MacroExpander":
        """The macros (_collect_macros) and column types
        (_collect_column_types) defined in every *.tex and *.sty under
        build_dir — papers ship their shorthands in custom .sty files too —
        concatenated in sorted path order, so a name defined twice keeps
        the definition later in that order."""
        files = sorted([*build_dir.rglob("*.tex"), *build_dir.rglob("*.sty")])
        src = "\n".join(strip_comments(p.read_text(errors="replace"))
                        for p in files)
        return cls(cls._collect_macros(src), cls._collect_column_types(src))

    @classmethod
    def _collect_macros(cls, src: str) -> dict[str, _MacroDef]:
        """Zero- and n-argument \\newcommand/\\renewcommand/\\providecommand/
        \\def and \\DeclareMathOperator definitions in src; a later
        definition wins, except that \\providecommand only fills a
        still-undefined name. A \\def with a delimited or parameter-carrying
        prototype is unsafe to substitute textually and is not collected. A
        \\let with letters-only name and target is collected as a
        zero-argument alias, but only when src defines the name exactly once
        and the target never."""
        macros: dict[str, _MacroDef] = {}
        defined: Counter = Counter()
        lets: list[tuple[str, str]] = []
        for m in cls._DEFINING_COMMAND.finditer(src):
            kind = m.group(1)
            named = cls._read_defined_name(src, m.end())
            if named is None:
                continue
            name, i = named
            defined[name] += 1
            if kind == "let":
                target = cls._read_let_target(src, i)
                if target is not None:
                    lets.append((name, target))
                continue
            if kind == "def" and not src.startswith("{", _skip_ws(src, i)):
                continue
            nargs, default = 0, None
            if kind.startswith(("newcommand", "renewcommand", "providecommand")):
                nargs, i = cls._read_arg_count(src, i)
                if src.startswith("[", i):
                    default, i = _read_group(src, i, "[", "]")
            body = cls._read_body(src, i)
            if body is None:
                continue
            if kind.startswith("DeclareMathOperator"):
                star = "*" if kind.endswith("*") else ""
                body = rf"\operatorname{star}{{{body}}}"
            if kind.startswith("providecommand"):
                macros.setdefault(name, _MacroDef(nargs, default, body))
            else:
                macros[name] = _MacroDef(nargs, default, body)
        # \let binds the target's meaning at definition time, textual
        # substitution at call time; the alias is installed only when the
        # sources define the name once and the target never.
        for name, target in lets:
            if defined[name] == 1 and not defined[target]:
                macros[name] = _MacroDef(0, None, target)
        return macros

    @classmethod
    def _collect_column_types(cls, src: str) -> dict[str, _MacroDef]:
        """The \\newcolumntype{X}[n]{body} definitions in src, X one
        character of any kind (`C`, `+`, `?`); a later definition wins."""
        column_types: dict[str, _MacroDef] = {}
        for m in re.finditer(r"\\newcolumntype(?![a-zA-Z])", src):
            i = _skip_ws(src, m.end())
            if not src.startswith("{", i):
                continue
            name, i = _read_group(src, i)
            name = name.strip()
            if len(name) != 1:
                continue
            nargs, i = cls._read_arg_count(src, i)
            body = cls._read_body(src, i)
            if body is not None:
                column_types[name] = _MacroDef(nargs, None, body)
        return column_types

    @classmethod
    def _read_defined_name(cls, src: str, i: int) -> tuple[str, int] | None:
        """The control word a definition at/after src[i] names, either
        {\\foo} or a bare \\foo, and the index after it; None for any other
        name."""
        i = _skip_ws(src, i)
        if src.startswith("{", i):
            name, i = _read_group(src, i)
            name = name.strip()
        else:
            nm = cls._CONTROL_WORD.match(src, i)
            if not nm:
                return None
            name, i = nm.group(), nm.end()
        return (name, i) if cls._CONTROL_WORD.fullmatch(name) else None

    @classmethod
    def _read_let_target(cls, src: str, i: int) -> str | None:
        """The target of \\let\\name=\\target or \\let\\name\\target, src[i]
        right after the name; None unless the target is a letters-only
        control word — the name running into `@` or the target being an
        @-internal prefix is no alias."""
        if src.startswith("@", i):
            return None
        i = _skip_ws(src, i)
        if src.startswith("=", i):
            i = _skip_ws(src, i + 1)
        tm = cls._CONTROL_WORD.match(src, i)
        if tm is None or src.startswith("@", tm.end()):
            return None
        return tm.group()

    @staticmethod
    def _read_arg_count(src: str, i: int) -> tuple[int, int]:
        """The [n] argument count at/after src[i] (0 without one) and the
        index after it."""
        i = _skip_ws(src, i)
        if not src.startswith("[", i):
            return 0, i
        spec, i = _read_group(src, i, "[", "]")
        return int(spec.strip() or "0"), i

    @staticmethod
    def _read_body(src: str, i: int) -> str | None:
        """The {body} group at/after src[i]; None without one, or when the
        body uses an @-internal name (\\@setfontsize) — its call sites stay
        unexpanded."""
        i = _skip_ws(src, i)
        if not src.startswith("{", i):
            return None
        body, _ = _read_group(src, i)
        return None if re.search(r"\\[a-zA-Z]*@", body) else body

    # ---- expansion -------------------------------------------------------

    def expand_document(self, doc: Document) -> Counter:
        """Expand the macros in every latex field of an extraction document,
        in place: tables', display formulas' and inline formulas'. Printed
        characters — plain strings, a formula's text — are page glyphs,
        never LaTeX, and stay untouched (a printed backslash followed by
        letters is no macro call). Returns the combined residual tally."""
        residual: Counter = Counter()
        for block in doc.blocks():
            if isinstance(block, (TableBlock, FormulaBlock)):
                block.latex, res = self.expand(block.latex)
                residual += res
        for formula in doc.inline_formulas():
            formula.latex, res = self.expand(formula.latex)
            residual += res
        return residual

    # A macro call site: a control word not running into `@`. Definition bodies
    # freeze `@`-names (\mathpalette\arc@arc) as single tokens under
    # \makeatletter, so a letters-only prefix of one is no call of the
    # collected macro — matching it would re-expand the macro inside its own
    # body forever.
    _CALL_WORD = re.compile(r"\\[a-zA-Z]+(?![a-zA-Z@])")

    # #n parameter marker; in ## the # is escaped, so the marker's # must be
    # unpaired.
    _PARAM = re.compile(r"(?<!#)#([1-9])")

    # What precedes a control word when it is being (re)defined in place
    # rather than called.
    _DEF_SITE = re.compile(
        r"\\(?:(?:re)?newcommand|providecommand)\*?\s*\{?\s*$"
        r"|\\(?:def|let)\s*$")

    _MAX_EXPANSIONS = 1000

    def expand(self, s: str) -> tuple[str, Counter]:
        """Substitute the macros throughout s, then expand the column types
        in its column specs — after the macros, so a \\multicolumn that a
        macro body introduces gets its spec rewritten too. A string whose
        macro rewrite exceeds the expansion budget (a self-feeding
        definition) reverts to its original text. Return (expanded,
        residual) where residual counts collected macros still standing —
        the calls of a reverted string, or a macro inside a pasted column
        type body."""
        residual: Counter = Counter()
        if not self._macros and not self._column_types:
            return s, residual
        seg, i, fuel = s, 0, 0
        while (m := self._CALL_WORD.search(seg, i)) is not None:
            md = self._called_macro(seg, m)
            if md is None:
                i = m.end()
                continue
            fuel += 1
            if fuel > self._MAX_EXPANSIONS:
                # Self-feeding definition (\def\a{\a x}): revert to the
                # original text — a half-rewritten string would ship partial
                # bodies — and leave the calls to the residual tally.
                seg = s
                break
            args, j = self._grab_args(md, seg, m.end())
            body = md.body
            rep = self._PARAM.sub(
                lambda pm: self._seam_pad(args[int(pm.group(1)) - 1],
                                          body, pm.start(), pm.end()),
                body) if args else body
            rep = self._seam_pad(rep, seg, m.start(), j)
            seg = seg[:m.start()] + rep + seg[j:]
            i = m.start()
        if self._column_types:
            seg = self._expand_column_specs(seg)
        for cw in self._CALL_WORD.finditer(seg):
            if cw.group() in self._macros:
                residual[cw.group()] += 1
        return seg, residual

    def _called_macro(self, s: str, m: re.Match) -> _MacroDef | None:
        """The collected macro the control word m calls; None for an
        uncollected name, the tail of a \\\\ control symbol, or the name
        argument of an inline (re)definition."""
        md = self._macros.get(m.group())
        if (md is None or _escaped(s, m.start())
                or self._DEF_SITE.search(s[max(0, m.start() - 30):m.start()])):
            return None
        return md

    def _grab_args(self, defn: _MacroDef, s: str, i: int
                   ) -> tuple[list[str], int]:
        """The arguments of a call of defn whose name ends at s[i], and the
        index after them: a [optional] first argument, or its default when
        the call gives none, when defn declares one; then one {group} or
        single token per remaining argument."""
        args: list[str] = []
        if defn.nargs and defn.default is not None:
            k = _skip_ws(s, i)
            if s.startswith("[", k):
                opt, i = _read_group(s, k, "[", "]")
                args.append(opt)
            else:
                args.append(defn.default)
        while len(args) < defn.nargs:
            arg, i = self._grab_arg(s, i)
            args.append(arg)
        return args, i

    # One argument token: a control word, an escaped pair, or a single
    # character.
    _TOKEN = re.compile(r"\\[a-zA-Z]+|\\.|.", re.S)

    def _grab_arg(self, s: str, i: int) -> tuple[str, int]:
        """Grab one macro argument at/after s[i]: a {group} or a single
        token."""
        i = _skip_ws(s, i)
        if i >= len(s):
            return "", i
        if s[i] == "{":
            return _read_group(s, i)
        tok = self._TOKEN.match(s, i)
        assert tok is not None  # `.` under re.S matches any char of the non-empty rest
        return tok.group(), tok.end()

    _CW_TAIL = re.compile(r"\\[a-zA-Z]+\Z")

    def _seam_pad(self, text: str, host: str, start: int, end: int) -> str:
        """text, about to replace host[start:end]: pad with a space on either
        side where a control word would otherwise fuse with an adjacent letter
        into a different control word (\\lvert + i -> \\lvert i, not
        \\lverti). TeX drops a space after a control word, so the padding is
        invisible."""
        if text[:1].isalpha() and self._CW_TAIL.search(host, 0, start):
            text = " " + text
        if host[end:end + 1].isalpha() and self._CW_TAIL.search(text):
            text += " "
        return text

    # ---- column specs ----------------------------------------------------

    # Where a column spec sits: the spec argument of a tabular-like
    # environment, or the second argument of \multicolumn.
    _SPEC_SITE = re.compile(r"\\(begin|multicolumn)(?![a-zA-Z])")
    _SPEC_ENVS = ("tabular", "tabular*", "tabularx", "array")
    _WIDTH_ENVS = ("tabular*", "tabularx")     # a {width} group precedes the spec

    def _expand_column_specs(self, s: str) -> str:
        """s with the collected column types expanded in every column spec:
        the spec argument of \\begin{tabular}, \\begin{tabular*}{width},
        \\begin{tabularx}{width} and \\begin{array}, each after an optional
        [pos], and the second argument of \\multicolumn. Whitespace between
        the parts is skipped (tagpdf's tex-AF writes `\\begin {array}`). A
        spec that is itself a macro call ({\\myspec}) is not rewritten."""
        out: list[str] = []
        pos = 0
        for m in self._SPEC_SITE.finditer(s):
            if m.start() < pos or _escaped(s, m.start()):
                continue
            i = m.end()
            if m.group(1) == "begin":
                i = _skip_ws(s, i)
                if not s.startswith("{", i):
                    continue
                env, i = _read_group(s, i)
                env = env.strip()
                if env not in self._SPEC_ENVS:
                    continue
                if env in self._WIDTH_ENVS:
                    i = _skip_ws(s, i)
                    if not s.startswith("{", i):
                        continue
                    _, i = _read_group(s, i)
                i = _skip_ws(s, i)
                if s.startswith("[", i):
                    _, i = _read_group(s, i, "[", "]")
            else:
                _, i = self._grab_arg(s, i)
            i = _skip_ws(s, i)
            if not s.startswith("{", i):
                continue
            spec, end = _read_group(s, i)
            if end - i != len(spec) + 2:        # unbalanced group: leave it
                continue
            out.append(s[pos:i + 1])
            out.append(self._rewrite_spec(spec))
            pos = end - 1
        out.append(s[pos:])
        return "".join(out)

    # The standard column letters that take one argument.
    _ARG_LETTERS = "pmb><@!"

    def _rewrite_spec(self, spec: str) -> str:
        """spec with the collected column types substituted, following the
        array package's own rewrite: a character naming a type is replaced by
        its body with the arguments grabbed like a macro's, and scanning
        restarts at the replacement so a type used inside another expands
        too; a collected type shadows a standard letter. The argument of
        p m b > < @ !, a bare {…}, a […] (siunitx's S[…]) and a control-word
        token are opaque; the group of *{n}{…} is scanned. Raises on a
        self-feeding type."""
        seg, i, fuel = spec, 0, 0
        while i < len(seg):
            c = seg[i]
            ct = self._column_types.get(c)
            if ct is not None:
                fuel += 1
                if fuel > self._MAX_EXPANSIONS:
                    raise ValueError(
                        f"column type {c!r} expands without end: {spec[:60]!r}")
                args, j = self._grab_args(ct, seg, i + 1)
                body = ct.body
                if args:
                    body = self._PARAM.sub(
                        lambda pm: args[int(pm.group(1)) - 1], body)
                seg = seg[:i] + body + seg[j:]
                continue
            if c == "*":
                j = _skip_ws(seg, i + 1)
                if seg.startswith("{", j):
                    _, j = _read_group(seg, j)
                    j = _skip_ws(seg, j)
                    i = j + 1 if seg.startswith("{", j) else j
                else:
                    i += 1
            elif c in self._ARG_LETTERS:
                _, i = self._grab_arg(seg, i + 1)
            elif c == "{":
                _, i = _read_group(seg, i)
            elif c == "[":
                _, i = _read_group(seg, i, "[", "]")
            elif c == "\\":
                tok = self._TOKEN.match(seg, i)
                assert tok is not None  # `.` under re.S matches any char of the non-empty rest
                i = tok.end()
            else:
                i += 1
        return seg
