"""LaTeX-source rewriting for the arxiv pipeline: patch_documentmetadata
injects \\DocumentMetadata, apply_source_wraps adds the table texsource wrap
and the tikzpicture Figure wrap, on top of a pylatexenc parse. Both entry
points are pure string transformations (body in, body out); a construct the
rewrite refuses raises a RewriteError subclass. File IO and the run-report
mapping live with the callers in arxiv_pipeline.
"""

from collections.abc import Callable, Collection, Iterator
from typing import NamedTuple

from pylatexenc.latexnodes import LatexArgumentSpec, LatexWalkerParseError
from pylatexenc.latexnodes.nodes import (
    LatexCharsNode,
    LatexCommentNode,
    LatexEnvironmentNode,
    LatexGroupNode,
    LatexMacroNode,
    LatexNode,
    LatexNodesVisitor,
    LatexSpecialsNode,
)
from pylatexenc.latexnodes.parsers import (
    LatexDelimitedVerbatimParser,
    LatexGeneralNodesParser,
    LatexParserBase,
    LatexStandardArgumentParser,
    LatexVerbatimEnvironmentContentsParser,
)
from pylatexenc.latexwalker import LatexWalker, get_default_latex_context_db
from pylatexenc.macrospec import EnvironmentSpec, LatexContextDb, MacroSpec

from groundtex.table_source import SOURCE_WRAPPER_TAG, encode_sources


class RewriteError(Exception):
    """A construct the rewrite refuses to touch. offset locates it in the body
    passed in; snippet is a short source excerpt starting there."""

    def __init__(self, message: str, offset: int | None = None,
                 snippet: str | None = None):
        super().__init__(message)
        self.offset = offset
        self.snippet = snippet


class WrapperUnsupportedError(RewriteError):
    """A tabular or tikzpicture sits behind a construct the wrap cannot span
    as a unit (an unregistered box macro's argument, or a node past the
    supported kinds)."""


class LongtableUnsupportedError(RewriteError):
    """The source uses longtable, which the texsource wrap does not support."""


class TableEnvUnsupportedError(RewriteError):
    """The source uses a tabularray table, which tagging does not mark as a
    table: its cells would become text paragraphs."""


class NoDocumentclassError(RewriteError):
    """The body carries no \\documentclass to anchor \\DocumentMetadata."""


class SourceParseError(RewriteError):
    """The document environment's body parsed to no nodes, leaving the file's
    content invisible to the rewrite passes."""


# Box macros that fold a tabular into an argument (declared with their argspecs
# in _build_latex_context). A box around an inline tabular is wrapped whole,
# outside the box: inside it the structure mis-nests and the auto-Table
# escapes the wrapper, orphaning the /AF source on an empty element.
_BOX_WRAPPER_MACROS = frozenset({"resizebox", "scalebox", "parbox"})

# Tabular environments the texsource wrap targets, and so the ones a table
# block's latex holds (table_html); longtable is refused instead
# (LongtableUnsupportedError).
TABULAR_ENVS = ("tabular", "tabular*", "tabularx")

# tabularray's table environments; the rewrite refuses them
# (TableEnvUnsupportedError).
TABULARRAY_ENVS = ("tblr", "longtblr", "talltblr")


class _DefinedNameArgParser(LatexParserBase):
    """Parses the name argument of the \\newcommand family: a braced name is
    read verbatim, so the named macro's own argspec is never applied inside
    the braces; a bare name takes the standard mandatory-argument parse."""

    def parse(self, latex_walker, token_reader, parsing_state, **kwargs):
        tok = token_reader.peek_token(parsing_state=parsing_state)
        if tok.tok == "brace_open":
            parser = LatexDelimitedVerbatimParser(delimiters=("{", "}"))
        else:
            parser = LatexStandardArgumentParser("{")
        return parser.parse(latex_walker, token_reader, parsing_state, **kwargs)


def _build_latex_context() -> LatexContextDb:
    """Default pylatexenc context, extended with the \\resizebox, \\scalebox and
    \\parbox box wrappers, verbatim name arguments for the \\newcommand family,
    and minted/comment as verbatim environments."""
    ctx = get_default_latex_context_db()

    # Box wrappers that may enclose a tabular, declared with their argspec so
    # pylatexenc folds each whole call into a single node that can be wrapped as a
    # unit (\resizebox{}{}{}; \scalebox{}[]{}; \parbox[..][..][..]{w}{t}). Only
    # wrappers verified to tag correctly belong here; any other one hits the
    # unsupported abort.
    ctx.add_context_category(
        "tagpdf-box-wrappers",
        macros=(MacroSpec("resizebox", "{{{"), MacroSpec("scalebox", "{[{"),
                MacroSpec("parbox", "[[[{{")),
        prepend=True)

    # \newcommand-family specs (default argspec *{[[{) with the name argument
    # swapped for the verbatim-capable parser: {\vec} would otherwise be parsed
    # as LaTeX, where \vec consumes the closing brace as its argument and the
    # failed parse discards the whole document body.
    name_args = ["*", LatexArgumentSpec(_DefinedNameArgParser()), "[", "[", "{"]
    # \newenvironment-family specs with the begin- and end-code arms read
    # verbatim (nested braces tracked): the arms hold half an environment each
    # (\newenvironment{cita}{\begin{quotation}}{\end{quotation}}), so parsing
    # them as LaTeX sends the begin-arm's environment hunting for its \end
    # through the rest of the document, hanging the body under this argument
    # where the wrap walks never look. Definition arms are token lists, not
    # document content; \newcommand bodies stay parsed so the tikz coverage
    # check still sees a picture defined there.
    env_args = ["*", "{", "[", "[",
                LatexArgumentSpec(LatexDelimitedVerbatimParser(delimiters=("{", "}"))),
                LatexArgumentSpec(LatexDelimitedVerbatimParser(delimiters=("{", "}")))]
    ctx.add_context_category(
        "tagpdf-command-definitions",
        macros=(MacroSpec("newcommand", arguments_spec_list=name_args),
                MacroSpec("renewcommand", arguments_spec_list=name_args),
                MacroSpec("providecommand", arguments_spec_list=name_args),
                MacroSpec("newenvironment", arguments_spec_list=env_args),
                MacroSpec("renewenvironment", arguments_spec_list=env_args),
                MacroSpec("provideenvironment", arguments_spec_list=env_args)),
        prepend=True)

    # minted/comment as verbatim, so a \begin{tabular} inside a listing or comment
    # block is not parsed and falsely wrapped (verbatim/lstlisting already are).
    def verbatim_body(name):
        def make_parser(token, nodeargd, arg_parsing_state_delta):
            return LatexVerbatimEnvironmentContentsParser(environment_name=name)
        return make_parser

    ctx.add_context_category(
        "tagpdf-verbatim-extras",
        environments=[
            EnvironmentSpec("minted", arguments_spec_list=["{"],
                            make_body_parser=verbatim_body("minted")),
            EnvironmentSpec("comment", arguments_spec_list=[],
                            make_body_parser=verbatim_body("comment")),
        ],
        prepend=True,
    )
    return ctx


def _parse_nodes(body: str) -> list[LatexNode]:
    """Parse body with the extended context into its toplevel node list."""
    nodes = LatexWalker(
        body, latex_context=_build_latex_context()
    ).parse_content(LatexGeneralNodesParser())[0]
    if nodes is None:
        raise ValueError("pylatexenc returned no node list; the source did not parse")
    return nodes


class _Edit(NamedTuple):
    """One rewrite splice: body[pos:end] is replaced with `replacement`."""
    pos: int
    end: int
    replacement: str


def _apply_edits(body: str, edits: list[_Edit]) -> str:
    """Splice the edits into body, back to front so earlier offsets stay
    valid. Splicing assumes disjoint spans — a nested edit would be
    overwritten by the enclosing one and shift every index behind it — so
    overlapping edits raise."""
    spans = sorted((e.pos, e.end) for e in edits)
    for (_, b), (c, _) in zip(spans, spans[1:]):
        if c < b:
            raise ValueError(f"overlapping rewrite edits at offsets {c}..{b}")
    new_body = body
    for e in sorted(edits, reverse=True):
        new_body = new_body[:e.pos] + e.replacement + new_body[e.end:]
    return new_body


def _find_environments(
    root: LatexNode | list[LatexNode],
    names: Collection[str],
) -> list[LatexEnvironmentNode]:
    """All environment nodes named in `names` anywhere under `root`, descending
    into macro and group arguments as well as bodies — e.g. a tabular inside
    \\resizebox{..}{..}{..}. A walk over environment bodies alone would miss
    those."""
    class _Collector(LatexNodesVisitor):
        def __init__(self):
            self.found: list[LatexEnvironmentNode] = []

        def visit_environment_node(self, node, **kwargs):
            if node.environmentname in names:
                self.found.append(node)
            return super().visit_environment_node(node, **kwargs)

    collector = _Collector()
    collector.start(root)
    return collector.found


def _content_nodes(nodes: list[LatexNode], body: str) -> list[LatexNode]:
    """The nodes that render as document content: the document environment's
    body when the file has one, the whole file for an \\input fragment.

    Raises SourceParseError when the document body parsed to no nodes —
    tolerant parsing discards the whole body over a malformed construct such
    as an unclosed brace group. A strict re-parse supplies the position."""
    documents = _find_environments(nodes, ("document",))
    if not documents:
        return nodes
    content = documents[0].nodelist
    if not content:
        try:
            LatexWalker(body, latex_context=_build_latex_context(),
                        tolerant_parsing=False).parse_content(LatexGeneralNodesParser())
            detail = "strict re-parse succeeded"
        except LatexWalkerParseError as e:
            detail = str(e)
        raise SourceParseError(f"document body parsed to no nodes: {detail}")
    return content


def is_comment_or_whitespace(n: LatexNode) -> bool:
    """Whether the node is a comment or whitespace-only chars/specials —
    the filler the sibling and anchor searches, and table_html's cell
    reading, skip over."""
    if isinstance(n, LatexCommentNode):
        return True
    if isinstance(n, LatexCharsNode):
        return not n.chars.strip()
    if isinstance(n, LatexSpecialsNode):
        return not n.specials_chars.strip()
    return False


def _group_is_macro_arg(nodelist: list[LatexNode], i: int) -> bool:
    """Whether the group at index i may be a preceding macro's argument — true when
    its nearest significant sibling (past comments and whitespace) is another group
    or a macro whose arguments the parser left unresolved — so that a wrap inside it
    would split the call."""
    prev = next((p for p in reversed(nodelist[:i])
                 if not is_comment_or_whitespace(p)), None)
    return (isinstance(prev, LatexGroupNode)
            or (isinstance(prev, LatexMacroNode)
                and not (prev.nodeargd and prev.nodeargd.argnlist)))


def _wrap_tabulars(nodes: list[LatexNode], body: str) -> list[_Edit]:
    """Source-NonStruct edits for the tabular-bearing nodes. A table float
    among them wraps on its own body — its content defers to float placement,
    so it cannot share a span with in-flow siblings — while the remaining
    nodes share one span from first to last, their tabular sources
    comma-joined in document order. Returns no edits when no node bears a
    tabular; raises on a tabular behind an unsupported wrapper.

    One span, never per node: a per-node wrap lets a later auto-Table escape its
    \\tagstructend when two tabulars share a line, collapsing several Tables onto
    one source. Each bearing node must span cleanly — an environment, a registered
    box macro, or a freestanding brace group — keeping the span outside any scaled
    box, inside which the structure mis-nests: the auto-Table escapes the
    wrapper, orphaning the /AF source on an empty element. The /AF
    source is only the inner tabular environment(s); the extractor maps the i-th
    source to the i-th auto-Table."""
    edits: list[_Edit] = []
    bearing: list[LatexNode] = []
    found: list[LatexEnvironmentNode] = []
    for i, n in enumerate(nodes):
        if (isinstance(n, LatexEnvironmentNode)
                and n.environmentname in ("table", "table*")):
            edits.extend(_wrap_tabulars(n.nodelist, body))
            continue
        tabulars_in_n = _find_environments(n, TABULAR_ENVS)
        if not tabulars_in_n:
            continue
        spans_cleanly = (isinstance(n, (LatexEnvironmentNode, LatexMacroNode))
                         or (isinstance(n, LatexGroupNode)
                             and not _group_is_macro_arg(nodes, i)))
        if not spans_cleanly:
            raise WrapperUnsupportedError(
                f"tabular at offset {n.pos} sits in an unsupported wrapper",
                offset=n.pos, snippet=body[n.pos:n.pos + 80])
        bearing.append(n)
        found.extend(tabulars_in_n)
    if not bearing:
        return edits
    # Outermost tabulars only — a tabular nested in another's cell is part of the
    # outer tabular's source already, not a separate panel.
    tabulars = sorted(
        (t for t in found
         if not any(u is not t and u.pos <= t.pos and t.pos_end <= u.pos_end
                    for u in found)),
        key=lambda t: t.pos)
    start, end = bearing[0].pos, bearing[-1].pos_end
    src = encode_sources([body[t.pos:t.pos_end] for t in tabulars])
    wrap = ("\\tagstructbegin{tag=" + SOURCE_WRAPPER_TAG
            + ", texsource={\\detokenize{" + src + "}}}%\n"
            + body[start:end] + "%\n\\tagstructend ")
    edits.append(_Edit(start, end, wrap))
    return edits


def _reachable_targets(nodelist: list[LatexNode],
                       is_target: Callable[[LatexNode], bool]
                       ) -> Iterator[LatexNode]:
    """The nodes is_target picks, in document order, among the nodes a wrap
    pass reaches: recursion enters the environment bodies and freestanding
    groups that are not targets themselves, but no macro arguments — a wrap
    inside an argument would split the call."""
    for i, n in enumerate(nodelist):
        if is_target(n):
            yield n
        elif (isinstance(n, LatexEnvironmentNode)
              or (isinstance(n, LatexGroupNode)
                  and not _group_is_macro_arg(nodelist, i))):
            yield from _reachable_targets(n.nodelist, is_target)


def _walk_tables(nodelist: list[LatexNode], body: str) -> list[_Edit]:
    """The source-NonStruct edits for every tabular the walk reaches
    (_reachable_targets), so a tabular in a macro definition or other
    argument is left to degrade to a text block. A table float or a center
    wraps at body level (_wrap_tabulars gives the floats among a center's
    children their own body spans); a tabular, or a box macro holding one,
    reached directly is wrapped on its own."""
    body_level = ("table", "table*", "center")

    def is_target(n: LatexNode) -> bool:
        return ((isinstance(n, LatexEnvironmentNode)
                 and n.environmentname in (*body_level, *TABULAR_ENVS))
                or (isinstance(n, LatexMacroNode) and n.macroname in _BOX_WRAPPER_MACROS))

    edits: list[_Edit] = []
    for n in _reachable_targets(nodelist, is_target):
        at_body_level = (isinstance(n, LatexEnvironmentNode)
                         and n.environmentname in body_level)
        edits.extend(_wrap_tabulars(n.nodelist if at_body_level else [n], body))
    return edits


def _walk_tikz(nodelist: list[LatexNode], body: str) -> list[_Edit]:
    """The Figure-wrap edits, one per tikzpicture the walk reaches
    (_reachable_targets); one that only appears inside a macro argument is
    caught by the coverage check in _apply_tikz_figure. A registered box
    macro bearing a tikzpicture is wrapped whole, outside the box, like the
    tabular pass."""
    def is_target(n: LatexNode) -> bool:
        return ((isinstance(n, LatexEnvironmentNode)
                 and n.environmentname == "tikzpicture")
                or (isinstance(n, LatexMacroNode) and n.macroname in _BOX_WRAPPER_MACROS
                    and bool(_find_environments(n, ("tikzpicture",)))))

    # Paragraph tagging is suspended across the picture so its node labels
    # land in the single Figure marked-content sequence instead of opening
    # text-unit/text paragraphs. The leading \par closes any open paragraph
    # while the para hooks still run (e.g. one opened by a stray \hspace
    # before the picture); the trailing \par closes the picture's own
    # paragraph while the hooks are off — either side unbalances the hook
    # counts, which tagpdf reports as an error at end-document, failing the
    # run.
    return [_Edit(n.pos, n.pos_end,
                  "\\par\n"
                  "\\tagpdfparaOff\n"
                  "\\tagstructbegin{tag=Figure}%\n"
                  "\\tagmcbegin{tag=Figure}%\n"
                  + body[n.pos:n.pos_end]
                  + "\\par\n\\tagmcend\n\\tagstructend\n\\tagpdfparaOn%\n")
            for n in _reachable_targets(nodelist, is_target)]


def _apply_tikz_figure(body: str) -> str:
    """Wrap each tikzpicture in the file's content nodes in a Figure structure
    element that carries the whole drawing as one Figure marked-content sequence.
    tagpdf does not tag TikZ output itself, so an unwrapped drawing reaches the
    struct tree as text paragraphs of its node labels; wrapped, it becomes the
    enclosing float's Figure partner and the extractor emits a picture block.

    Raises WrapperUnsupportedError for a tikzpicture the walk cannot wrap as a
    unit (one sitting in an unregistered macro's argument or a definition
    body)."""
    nodes = _parse_nodes(body)
    content = _content_nodes(nodes, body)
    edits = _walk_tikz(content, body)

    # Every tikzpicture in the content must sit inside a wrap span — one the
    # walk could not reach would silently degrade to text paragraphs.
    for t in _find_environments(content, ("tikzpicture",)):
        if not any(e.pos <= t.pos and t.pos_end <= e.end for e in edits):
            raise WrapperUnsupportedError(
                f"tikzpicture at offset {t.pos} sits in an unsupported wrapper",
                offset=t.pos, snippet=body[t.pos:t.pos + 80])

    return _apply_edits(body, edits)


def patch_documentmetadata(body: str) -> str:
    """Insert \\DocumentMetadata (pdfversion 2.0, tagging on, math tagging
    setup, untagged content left unmarked) and \\RequirePackage{luatex85}
    before the body's first real token; a body without \\documentclass
    raises NoDocumentclassError."""
    metadata = (
        "\\DocumentMetadata{\n"
        "  pdfversion = 2.0,\n"
        "  tagging = on,\n"
        # tagunmarked=false: content that tagging misses gets no marked
        # content instead of an /Artifact mark.
        "  tagging-setup = {math/setup={mathml-SE, tex-AF},"
        " activate/tagunmarked=false}\n"
        "}\n"
        # LuaTeX dropped the pdfTeX primitives (\pdfoutput, \pdfpagewidth,
        # \pdfmapline, …); luatex85 aliases them all, so a paper's pdfTeX-era
        # assignments and reads keep working.
        "\\RequirePackage{luatex85}\n"
    )
    nodes = _parse_nodes(body)
    if not any(isinstance(n, LatexMacroNode) and n.macroname == "documentclass"
               for n in nodes):
        raise NoDocumentclassError(r"\documentclass not found")

    # \DocumentMetadata has to be the document's first command, and even
    # \documentclass may be preceded by e.g. \RequirePackage — so anchor before
    # the first real node.
    insert_at = next(n.pos for n in nodes if not is_comment_or_whitespace(n))
    return body[:insert_at] + metadata + body[insert_at:]


def _apply_table_texsource(body: str) -> str:
    """Wrap each tabular with \\tagstructbegin{tag=NonStruct, texsource=…}, so its
    raw LaTeX source ships as an /AF Source stream on a NonStruct ancestor of
    tagpdf's auto-Table. One walk over the file's content nodes (see
    _content_nodes) covers every placement — in a table/table* float, bare in
    the body, in a center, or in a box macro — so the extractor keeps them as
    tables instead of degrading them to text blocks.

    The /AF source is only the inner tabular environment(s); caption, label,
    \\centering and any presentation wrapper are dropped (the caption ships
    separately as a caption block, and no parser reproduces a scaling box).

    Raises on longtable, on tabularray tables and on an unsupported
    wrapper."""
    nodes = _parse_nodes(body)

    longtables = _find_environments(nodes, ("longtable",))
    if longtables:
        lt = longtables[0]
        raise LongtableUnsupportedError(
            f"longtable at offset {lt.pos} is not supported", offset=lt.pos)

    tblrs = _find_environments(nodes, TABULARRAY_ENVS)
    if tblrs:
        tb = tblrs[0]
        raise TableEnvUnsupportedError(
            f"{tb.environmentname} at offset {tb.pos} is not supported", offset=tb.pos)

    edits = _walk_tables(_content_nodes(nodes, body), body)
    return _apply_edits(body, edits)


def apply_source_wraps(body: str) -> str:
    """Both wrap passes on one body: the table texsource wrap, then the
    tikzpicture Figure wrap. The order is a contract — the tikz pass
    re-parses the body the table pass already edited, so a tikzpicture
    nested inside a wrapped table span gets its own wrap inside it, where
    a single collection pass would refuse the two edits as overlapping,
    and the table walk never inspects nodes behind fresh wrap macros.

    Raises a RewriteError subclass for a construct either pass refuses:
    longtable, a tabular or tikzpicture behind an unsupported wrapper, or
    a document body that parsed to no nodes."""
    return _apply_tikz_figure(_apply_table_texsource(body))
