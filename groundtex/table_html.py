"""Table HTML for the extraction: every table block's tagged cells (its
rows) rendered to HTML, with the header rows and row spans its latex
declares.

The cells come from the tags, so their text is what the page prints —
citations as numbered, references resolved, macros typeset. Two things the
tags do not record come from the table's latex: which rows form the header,
and which cells span several rows. latex-lab tags every \\multirow cell as a
plain cell above empty ones; the span is restored here. Both are laid onto
the tag grid only when the latex describes the same table: as many rows as
the tags have, each \\multirow on a non-empty cell of its width. Otherwise
the table renders without header and row spans.

The header rows are the rows through the first row with a horizontal rule
below it, provided a row follows the rule and a cell above it holds
something (a rule under leading spacer rows closes no header); a table
without such a rule has no header. A \\multirow{n} spans the n rows from
its own downward, a negative n the rows above it, but only over cells that
are empty in the tags: authors often claim more rows than the span covers,
and the span stops at the first covered cell holding text. A row or column
whose every cell is empty (a spacer row, an @{} gap column, a declared but
unused column) is dropped, shrinking the spans across it.

The HTML is a <table> of <tr> rows, header-row cells <th>, all others <td>,
no <thead>/<tbody>, only colspan and rowspan attributes, one line. Cell
content is text plus a formula as `$…$` (formulas that touch as one), a
sub/superscript or footnote mark as <sub>/<sup>, a graphic as <img>, a
nested tabular of one column (\\makecell, a stacked header) as its lines
joined by <br>, any other nested tabular as a nested <table> (without
header and row spans); text is HTML-escaped, whitespace runs collapse to
one space.
"""
import html
import re
from dataclasses import dataclass
from typing import NamedTuple

from pylatexenc.latexnodes.nodes import (
    LatexCharsNode,
    LatexEnvironmentNode,
    LatexGroupNode,
    LatexMacroNode,
    LatexNode,
    LatexSpecialsNode,
)
from pylatexenc.latexnodes.parsers import LatexGeneralNodesParser
from pylatexenc.latexwalker import LatexWalker

from groundtex.schema import (
    Content,
    Document,
    ExtractionError,
    FormulaSpan,
    TableBlock,
    TableCell,
    TableRows,
    TextSpan,
)
from groundtex.tex_formulas import canonical_formula
from groundtex.tex_rewrite import TABULAR_ENVS, is_comment_or_whitespace


class TableGridError(ExtractionError):
    """A tagged table's rows cover different widths: tagging split a cell
    into several, so the cells no longer form a grid."""


def tables_to_html(doc: Document) -> None:
    """Set html on every table block of an extraction document from its
    cells and its latex."""
    for block in doc.blocks():
        if isinstance(block, TableBlock):
            grid = _Grid.of(block.rows)
            layout = _SourceLayout.parse(block.latex)
            if layout is not None:
                grid.apply(layout)
            block.html = grid.render()


@dataclass(eq=False)
class _Cell:
    """A rendered cell; identity, not value, tells cells apart in the grid."""
    html: str
    header: bool = False


@dataclass
class _Span:
    """A \\multirow cell of the latex: row and first column (counted in
    grid columns), its width and its row count n (negative: upward)."""
    row: int
    column: int
    width: int
    n: int


@dataclass
class _SourceLayout:
    """What the latex says beyond the tags: its row count, the rows with a
    horizontal rule below them that another row follows, and the
    \\multirow cells."""
    rows: int
    ruled_below: set[int]
    spans: list[_Span]

    _ROW_ENDS = {"\\", "tabularnewline"}
    _RULES = {"hline", "toprule", "midrule", "bottomrule", "cline", "cmidrule",
              "specialrule", "Xhline", "hhline", "cdashline", "hdashline"}
    # Set between rows, outside any cell: vertical space, rule colour.
    _ROW_GAPS = {"addlinespace", "noalign", "arrayrulecolor"}
    # pylatexenc knows none of these macros' arguments and leaves them as
    # the following sibling nodes: {2-3} groups, (lr) and [1pt] chars.
    _BRACKET_ARG = re.compile(r"\s*(\[[^\]]*\]|\([^)]*\))")

    @classmethod
    def parse(cls, latex: str) -> "_SourceLayout | None":
        """The layout of the tabular in latex; None when no tabular parses
        or a \\multicolumn width is no number. Rows end at the top-level \\\\
        and \\tabularnewline, where TeX starts a new row — a \\\\ inside a
        cell's group (\\makecell{a\\\\b}) belongs to that cell; text after
        the last one is a row only if it holds something."""
        nodes = LatexWalker(latex).parse_content(LatexGeneralNodesParser())[0] or []
        tabular = next((n for n in nodes if isinstance(n, LatexEnvironmentNode)
                        and n.environmentname in TABULAR_ENVS), None)
        if tabular is None:
            return None
        rows: list[list[list[LatexNode]]] = []
        cells: list[list[LatexNode]] = [[]]
        ruled_below: set[int] = set()  # rows with a rule right below them
        has_content = False
        in_args = False  # directly behind a row end, rule or row gap
        for n in tabular.nodelist:
            if isinstance(n, LatexMacroNode) and n.macroname in cls._ROW_ENDS:
                rows.append(cells)
                cells, has_content, in_args = [[]], False, True
                continue
            if isinstance(n, LatexMacroNode) and n.macroname in cls._RULES | cls._ROW_GAPS:
                if n.macroname in cls._RULES and rows and not has_content:
                    ruled_below.add(len(rows))
                in_args = True
                continue
            if in_args and cls._is_argument(n):
                continue
            in_args = False
            if isinstance(n, LatexSpecialsNode) and n.specials_chars == "&":
                cells.append([])
                has_content = True
                continue
            cells[-1].append(n)
            has_content = has_content or not is_comment_or_whitespace(n)
        if has_content:
            rows.append(cells)

        spans: list[_Span] = []
        for r, row in enumerate(rows):
            column = 0
            for cell in row:
                width = cls._multicolumn_width(cell)
                if width is None:
                    return None
                n = cls._multirow_rows(cell)
                if n is not None and abs(n) >= 2:
                    spans.append(_Span(r, column, width, n))
                column += width
        return cls(len(rows), {k for k in ruled_below if k < len(rows)}, spans)

    @classmethod
    def _is_argument(cls, n: LatexNode) -> bool:
        """Whether n is (whitespace around) arguments of the row end, rule
        or row gap just before it."""
        if isinstance(n, LatexGroupNode):
            return True
        if isinstance(n, LatexCharsNode):
            chars = n.chars
            while m := cls._BRACKET_ARG.match(chars):
                chars = chars[m.end():]
            return not chars.strip()
        return False

    @classmethod
    def _multicolumn_width(cls, cell: list[LatexNode]) -> int | None:
        """The column count of a \\multicolumn cell, 1 for any other cell,
        None when the count is no number."""
        significant = [n for n in cell if not is_comment_or_whitespace(n)]
        if not (significant and isinstance(significant[0], LatexMacroNode)
                and significant[0].macroname == "multicolumn"):
            return 1
        group = next((n for n in significant[1:] if isinstance(n, LatexGroupNode)), None)
        try:
            return int(cls._chars(group).strip())
        except ValueError:
            return None

    @classmethod
    def _multirow_rows(cls, nodes: list[LatexNode]) -> int | None:
        """The row count of the first \\multirow among the nodes, groups
        searched too (a \\multicolumn's body), nested tabulars not; None
        without one or when the count is no number. A fractional count
        spans the rows TeX reads it as (2.5 → 2)."""
        for i, n in enumerate(nodes):
            if isinstance(n, LatexMacroNode) and n.macroname == "multirow":
                group = next((g for g in nodes[i + 1:] if isinstance(g, LatexGroupNode)),
                             None)
                try:
                    return int(float(cls._chars(group)))
                except ValueError:
                    return None
            if isinstance(n, LatexGroupNode):
                found = cls._multirow_rows(n.nodelist)
                if found is not None:
                    return found
        return None

    @staticmethod
    def _chars(group: LatexGroupNode | None) -> str:
        """The plain characters of a group's direct children."""
        if group is None:
            return ""
        return "".join(n.chars for n in group.nodelist if isinstance(n, LatexCharsNode))


class _Grid:
    """A table as a matrix of slots, slots[r][j] being the cell covering
    row r and column j; a cell spanning rows or columns fills a rectangle
    of slots. Spans are read off the matrix at render time, so dropping a
    row or column shrinks every span across it."""

    class _Extent(NamedTuple):
        """The rows and the columns whose slots a cell fills."""
        rows: set[int]
        columns: set[int]

    def __init__(self, slots: list[list[_Cell]]):
        self.slots = slots

    @classmethod
    def of(cls, rows: TableRows) -> "_Grid":
        """The grid of a table's tagged rows, each cell filling as many
        slots as its column span. Raises TableGridError when the rows cover
        different widths."""
        slots = [[c for cell in row for c in [_Cell(cls._cell_html(cell))] * cell.colspan]
                 for row in rows]
        if len({len(row) for row in slots}) > 1:
            raise TableGridError(
                f"tagged rows of different widths: {[len(row) for row in slots]}")
        return cls(slots)

    def apply(self, layout: _SourceLayout) -> None:
        """Mark the header rows and extend the row spans, provided the
        layout describes this grid; otherwise leave the grid as tagged."""
        if not self._matches(layout):
            return
        for span in layout.spans:
            self._extend(span)
        # After the spans: a cell an upward span moved into a header row is
        # a header cell too. A rule under leading empty rows
        # (\\[-1.8ex]\hline) closes no header.
        header_rows = min((k for k in layout.ruled_below
                           if any(c.html for row in self.slots[:k] for c in row)),
                          default=0)
        for row in self.slots[:header_rows]:
            for cell in row:
                cell.header = True

    def _matches(self, layout: _SourceLayout) -> bool:
        """Whether the layout has the grid's row count and each \\multirow
        sits on a non-empty cell of exactly its columns."""
        if layout.rows != len(self.slots):
            return False
        for span in layout.spans:
            row = self.slots[span.row]
            first, last = span.column, span.column + span.width - 1
            if last >= len(row):
                return False
            cell = row[first]
            if (not cell.html or row[last] is not cell
                    or (first > 0 and row[first - 1] is cell)
                    or (last + 1 < len(row) and row[last + 1] is cell)):
                return False
        return True

    def _extend(self, span: _Span) -> None:
        """Let the span's cell take over the rows below it (above it for a
        negative count) while its columns there hold only empty cells of
        their own."""
        cell = self.slots[span.row][span.column]
        columns = range(span.column, span.column + span.width)
        step = 1 if span.n > 0 else -1
        for k in range(1, abs(span.n)):
            r = span.row + k * step
            if not 0 <= r < len(self.slots):
                return
            for j in columns:
                covered = self.slots[r][j]
                extent = self._extent(covered)
                if (covered.html or extent.rows != {r}
                        or not extent.columns <= set(columns)):
                    return
            for j in columns:
                self.slots[r][j] = cell

    def _extent(self, cell: _Cell) -> "_Grid._Extent":
        """The rows and the columns whose slots the cell fills."""
        rows: set[int] = set()
        columns: set[int] = set()
        for r, row in enumerate(self.slots):
            for j, c in enumerate(row):
                if c is cell:
                    rows.add(r)
                    columns.add(j)
        return self._Extent(rows, columns)

    def render(self) -> str:
        """The grid without empty rows and columns, as one-line HTML."""
        self._drop_empty()
        out = ["<table>"]
        emitted: set[int] = set()
        for row in self.slots:
            out.append("<tr>")
            for cell in row:
                if id(cell) in emitted:
                    continue
                emitted.add(id(cell))
                extent = self._extent(cell)
                attrs = "".join(f' {name}="{n}"' for name, n
                                in (("colspan", len(extent.columns)),
                                    ("rowspan", len(extent.rows))) if n > 1)
                tag = "th" if cell.header else "td"
                out.append(f"<{tag}{attrs}>{cell.html}</{tag}>")
            out.append("</tr>")
        out.append("</table>")
        return "".join(out)

    def _drop_empty(self) -> None:
        """Drop each row, then each column, all of whose cells are empty or
        reach into another row (column) — one at a time, since a cell
        reaching into its neighbour only stays when that neighbour does."""
        for r in reversed(range(len(self.slots))):
            if all(not c.html or self._extent(c).rows != {r} for c in self.slots[r]):
                del self.slots[r]
        for j in reversed(range(len(self.slots[0]) if self.slots else 0)):
            if all(not row[j].html or self._extent(row[j]).columns != {j}
                   for row in self.slots):
                for row in self.slots:
                    del row[j]

    def render_nested(self) -> str:
        """The grid as content of the cell holding it: one column as its
        lines joined by <br>, any other shape as a nested <table>."""
        self._drop_empty()
        if all(len(row) == 1 for row in self.slots):
            return "<br>".join(row[0].html for row in self.slots)
        return self.render()

    @classmethod
    def _cell_html(cls, cell: TableCell) -> str:
        """A tagged cell's HTML content: its text, then one <img> per
        graphic, then its nested tables, whitespace runs collapsed."""
        parts = [cls._content_html(cell.content), *["<img>"] * cell.pictures,
                 *[cls.of(nested).render_nested() for nested in cell.tables]]
        return " ".join(" ".join(parts).split())

    _SCRIPT_TAGS = {"subscript": "sub", "superscript": "sup", "footnote_mark": "sup"}

    @classmethod
    def _content_html(cls, content: Content) -> str:
        """Inline content as HTML: text escaped, a formula as its `$…$`
        latex, a script or footnote mark in <sub>/<sup>. Formulas that touch
        (a dcolumn number typeset as two halves, $0$ and $.216$) join into
        one."""
        out = []
        formula: str | None = None  # the open run of touching formulas
        for item in content:
            if isinstance(item, FormulaSpan):
                body = item.latex[1:-1]  # inside the $…$
                formula = body if formula is None else canonical_formula(f"{formula} {body}")
                continue
            if formula is not None:
                out.append(html.escape(f"${formula}$"))
                formula = None
            if isinstance(item, str):
                out.append(html.escape(item))
            else:
                inner = cls._content_html(item.content)
                tag = cls._SCRIPT_TAGS.get(item.category) if isinstance(item, TextSpan) else None
                out.append(f"<{tag}>{inner}</{tag}>" if tag else inner)
        if formula is not None:
            out.append(html.escape(f"${formula}$"))
        return "".join(out)
