"""Canonical formula LaTeX for the extraction's formula fields.

tagpdf writes the tex-AF by stringifying the grabbed token list, which puts
a space after every control word (`\\begin {equation}`, `\\mathcal {F}`); an
expanded macro body (tex_macros) is pasted verbatim with its source
newlines; author `\\label{…}` groups ride along because the attachment is
the unexpanded input. canonicalize_formulas rewrites every formula field
into one canonical string: the same TeX token list serialized once, without
numbering tokens (`\\label`, `\\tag`, `\\nonumber`, `\\notag` — the
extraction captures no equation numbers), whitespace runs as one space, a
space after a control word only where the next token starts with a letter.
An inline span's field is that canonical `$…$` string. A display block's
field is the `$$…$$` form, Markdown's display-math notation: the author's display
environment gives way to the one that sets the same layout inside an
existing formula (`aligned`, `alignedat`, `gathered`), since `$$` opens
display math itself.
"""

from groundtex.schema import Document, FormulaBlock


def _is_control_word(token: str) -> bool:
    return token.startswith("\\") and token[1:2].isalpha()


def _tex_tokens(s: str) -> list[str]:
    """TeX's tokenization of s under document catcodes: a backslash and
    letters is a control word and swallows the spaces after it, a backslash
    and one other character is a control symbol, a run of spaces is one
    space token, anything else is one character. Letters are Unicode
    letters, as under LuaTeX. A backslash before a line end or tab is
    LaTeX's \\^^M, defined as the control space. Leading and trailing spaces
    are dropped."""
    # The characters TeX reads as a space: blank and tab (catcode 10) and
    # the line ends (catcode 5). Other Unicode whitespace is a character
    # token; a no-break space U+00A0 sets a tie under LuaLaTeX.
    spaces = " \t\r\n"
    tokens: list[str] = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            j = i + 1
            while j < n and s[j].isalpha():
                j += 1
            if j > i + 1:
                tokens.append(s[i:j])
                while j < n and s[j] in spaces:
                    j += 1
                i = j
                continue
            if j == n:
                raise ValueError(
                    f"formula source ends in a lone backslash: {s[-60:]!r}")
            tokens.append("\\ " if s[j] in spaces else s[i:j + 1])
            i = j + 1
            continue
        if c in spaces:
            if tokens and tokens[-1] != " ":
                tokens.append(" ")
            i += 1
            continue
        tokens.append(c)
        i += 1
    if tokens and tokens[-1] == " ":
        tokens.pop()
    return tokens


def _drop_numbering_tokens(tokens: list[str]) -> list[str]:
    """tokens without \\label{…}, \\tag{…}, \\tag*{…}, \\nonumber and
    \\notag: the equation number and its cross-reference name, which the
    extraction never captures (a display block has no text). A \\label or
    \\tag without a brace group, or with an unclosed one, raises."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        command = tokens[i]
        if command not in ("\\label", "\\tag", "\\nonumber", "\\notag"):
            out.append(command)
            i += 1
            continue
        start, i = i, i + 1
        if command == "\\tag" and tokens[i:i + 1] == ["*"]:
            i += 1
        if command in ("\\label", "\\tag"):
            if tokens[i:i + 1] != ["{"]:
                raise ValueError(f"{command} without a brace group: "
                                 f"{''.join(tokens[start:start + 12])!r}")
            depth = 0
            while True:
                if i == len(tokens):
                    raise ValueError(f"unclosed {command} group: "
                                     f"{''.join(tokens[start:start + 12])!r}")
                depth += {"{": 1, "}": -1}.get(tokens[i], 0)
                i += 1
                if depth == 0:
                    break
    return out


def _join_tokens(tokens: list[str]) -> str:
    """The tokens as one string, carrying only the spaces a string can
    carry: a space token stands between two other tokens, and not after a
    control word, which would swallow it; a control word is followed by a
    space where the next token starts with a letter, so the two do not fuse.
    Tokenizes back to the same list, minus the space tokens dropped."""
    out: list[str] = []
    for token in tokens:
        if token == " ":
            if out and out[-1] != " " and not _is_control_word(out[-1]):
                out.append(" ")
            continue
        if out and _is_control_word(out[-1]) and token[0].isalpha():
            out.append(" ")
        out.append(token)
    if out and out[-1] == " ":
        out.pop()
    return "".join(out)


def canonical_formula(s: str) -> str:
    """s re-serialized from its TeX tokens: numbering tokens dropped, one
    space per whitespace run, a space after a control word only where the
    next token starts with a letter. Tokenizes back to the same token list
    as s (minus the numbering) and is a fixed point of itself."""
    return _join_tokens(_drop_numbering_tokens(_tex_tokens(s)))


def display_formula_in_dollars(s: str) -> str:
    """The `$$…$$` form of a display environment's source: canonical_formula
    of s with the outer environment replaced by the one that sets the same
    layout inside an existing formula, star dropped, arguments kept. `$$`
    opens display math itself, and MathJax and KaTeX reject a display
    environment nested in it; KaTeX knows no eqnarray, multline or flalign
    at all. Raises when s is not one environment or the environment has no
    inner form."""
    # eqnarray keeps its three-column rows, which aligned sets with a gap
    # after the relation; multline loses its first-left, last-right stagger.
    inner_environment = {
        "equation": None,
        "align": "aligned", "flalign": "aligned", "eqnarray": "aligned",
        "alignat": "alignedat",
        "gather": "gathered", "multline": "gathered",
    }
    formula = canonical_formula(s)
    head, _, rest = formula.partition("}")      # \begin{name  |  body\end{name}
    name = head.removeprefix("\\begin{")
    body = rest.removesuffix(f"\\end{{{name}}}")
    if not head.startswith("\\begin{") or body == rest:
        raise ValueError(f"display formula is not one environment: {formula[:80]!r}")
    if name.rstrip("*") not in inner_environment:
        raise ValueError(f"display environment without an inner form: {name}")
    inner = inner_environment[name.rstrip("*")]
    body = canonical_formula(body)              # drops the space tokens at its edges
    if inner is not None:
        body = f"\\begin{{{inner}}}{body}\\end{{{inner}}}"
    return f"$${body}$$"


def canonicalize_formulas(doc: Document) -> None:
    """Rewrite the latex of every formula of an extraction document in
    place: an inline formula's into its canonical form, a display
    formula's into its `$$…$$` form. Runs after macro expansion, which
    pastes definition bodies verbatim."""
    for block in doc.blocks():
        if isinstance(block, FormulaBlock):
            block.latex = display_formula_in_dollars(block.latex)
    for formula in doc.inline_formulas():
        formula.latex = canonical_formula(formula.latex)
