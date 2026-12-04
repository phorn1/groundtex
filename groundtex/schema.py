"""The extraction document: one typed model for what the extractor emits,
serialized to JSON only at the output edge (Document.to_json).

The JSON shape (specified in docs/format.md):

  { source_pdf, pages: [
      { page_no (1-based),
        blocks: [ { label, bbox?, level?, latex?,
                    text?, content?, html?, cut_before?, cut_after? } ]
      }
  ]}

Each block class carries exactly its category's fields. A page's blocks are
in reading order; the array order is the only order there is.

bbox = [x0, y0, x1, y1] in PDF points, origin top-left with y growing
downward (playa's default screen space), rounded to 0.1 pt. Every block and
span carries one; bboxes are decorative (the eval pipeline doesn't compare
coordinates), so to_json writes them only on request.

`content` is what the page shows, as an ordered list of plain strings and
spans, each span in place of its characters. A formula span keeps its
printed characters as `text` beside its `latex`; every other span holds its
characters as a nested content list, so spans nest (a formula set as a
superscript sits inside the superscript's content). Joining the strings and
the formulas' `text`, recursively, gives the block's plain text.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, NamedTuple, TypeAlias


class BBox(NamedTuple):
    x0: float
    y0: float
    x1: float
    y1: float

    def union(self, other: "BBox") -> "BBox":
        return BBox(min(self.x0, other.x0), min(self.y0, other.y0),
                    max(self.x1, other.x1), max(self.y1, other.y1))


# ---- spans ---------------------------------------------------------------

@dataclass(kw_only=True)
class FormulaSpan:
    """An inline formula: its printed characters and its LaTeX source."""
    category: ClassVar[Literal["formula"]] = "formula"
    text: str
    latex: str
    bbox: BBox


TextSpanCategory: TypeAlias = Literal[
    "subscript", "superscript", "footnote_mark", "footnote_label",
    "bold", "italic"]


@dataclass(kw_only=True)
class TextSpan:
    """A sub/superscript (\\textsubscript / \\textsuperscript), a footnote
    mark in the running text, the leading label of a footnote body, or a
    run of text printed in a bold or italic font."""
    category: TextSpanCategory
    content: "Content"
    bbox: BBox


@dataclass(kw_only=True)
class HeadingSpan:
    """A run-in paragraph/subparagraph heading, opening the content of the
    paragraph it shares its first line with."""
    category: ClassVar[Literal["section_header"]] = "section_header"
    level: str
    content: "Content"
    bbox: BBox


Span: TypeAlias = FormulaSpan | TextSpan | HeadingSpan
Content: TypeAlias = list[str | Span]


# ---- blocks --------------------------------------------------------------

@dataclass(kw_only=True)
class TextBearing:
    """A block whose text is assembled from the page. Visible content
    painted between its characters, or a column break, cuts it into one
    block per fragment: the fragment before a cut is cut_after, the one
    after it cut_before (a middle fragment both). A cut by the block's own
    in-flow content (a display formula, a subfigure graphic) sets no flag."""
    cut_before: bool = False
    cut_after: bool = False


TextCategory: TypeAlias = Literal["title", "text", "caption", "footnote"]
BlockCategory: TypeAlias = TextCategory | Literal[
    "section_header", "code", "table", "formula", "picture"]


@dataclass(kw_only=True)
class TextBlock(TextBearing):
    """A paragraph-like block: the document title, body text (list items
    and theorem heads included), a caption, a footnote body."""
    category: TextCategory
    content: Content
    bbox: BBox


@dataclass(kw_only=True)
class HeadingBlock(TextBearing):
    """A sectioning heading; level is the sectioning tag name (section,
    subsection, subsubsection, paragraph, subparagraph)."""
    category: ClassVar[Literal["section_header"]] = "section_header"
    level: str
    content: Content
    bbox: BBox


@dataclass(kw_only=True)
class CodeBlock(TextBearing):
    """A verbatim environment: its lines joined with newlines, indentation
    kept."""
    category: ClassVar[Literal["code"]] = "code"
    text: str
    bbox: BBox


@dataclass(kw_only=True)
class TableCell:
    """One cell of a tagged table (a TD or TH): its content, its graphics
    and nested tabulars, and its column span."""
    content: Content
    pictures: int = 0
    tables: list["TableRows"] = field(default_factory=list)
    colspan: int = 1


# A tagged table's cells, row by row.
TableRows: TypeAlias = list[list[TableCell]]


@dataclass(kw_only=True)
class TableBlock:
    """A tabular with its LaTeX source, its cells as tagged (rows; rendered
    into html, never serialized) and, once rendered, its HTML."""
    category: ClassVar[Literal["table"]] = "table"
    latex: str
    bbox: BBox
    rows: TableRows
    html: str | None = None


@dataclass(kw_only=True)
class FormulaBlock:
    """A display formula with its LaTeX source."""
    category: ClassVar[Literal["formula"]] = "formula"
    latex: str
    bbox: BBox


@dataclass(kw_only=True)
class PictureBlock:
    """A graphic; it carries only its position."""
    category: ClassVar[Literal["picture"]] = "picture"
    bbox: BBox


Block: TypeAlias = (TextBlock | HeadingBlock | CodeBlock
                    | TableBlock | FormulaBlock | PictureBlock)


# ---- document ------------------------------------------------------------

@dataclass
class Page:
    page_no: int  # 1-based
    blocks: list[Block] = field(default_factory=list)


@dataclass
class Document:
    source_pdf: str
    pages: list[Page]

    def blocks(self) -> Iterator[Block]:
        """Every block, page by page in reading order."""
        for page in self.pages:
            yield from page.blocks

    def inline_formulas(self) -> Iterator[FormulaSpan]:
        """Every inline formula in every block's content, table cells
        included."""
        for block in self.blocks():
            if isinstance(block, (TextBlock, HeadingBlock)):
                yield from inline_formulas(block.content)
            elif isinstance(block, TableBlock):
                yield from _cell_formulas(block.rows)

    def to_json(self, include_bboxes: bool) -> dict[str, Any]:
        return {"source_pdf": self.source_pdf,
                "pages": [{"page_no": page.page_no,
                           "blocks": [_block_json(b, include_bboxes)
                                      for b in page.blocks]}
                          for page in self.pages]}


def inline_formulas(content: Content) -> Iterator[FormulaSpan]:
    """The formula spans of a content list, nested ones included."""
    for item in content:
        if isinstance(item, FormulaSpan):
            yield item
        elif not isinstance(item, str):
            yield from inline_formulas(item.content)


def _cell_formulas(rows: TableRows) -> Iterator[FormulaSpan]:
    """The formula spans of a table's cells, nested tables' included."""
    for row in rows:
        for cell in row:
            yield from inline_formulas(cell.content)
            for nested in cell.tables:
                yield from _cell_formulas(nested)


class ExtractionError(Exception):
    """A construct the extraction cannot represent faithfully; it aborts
    rather than emit a wrong document, each case a subclass. snippet is a
    short source excerpt the pipeline surfaces in its run report."""

    def __init__(self, message: str, snippet: str | None = None):
        super().__init__(message)
        self.snippet = snippet


def join_content(*parts: Content) -> Content:
    """The content lists concatenated, adjacent strings merged into one."""
    joined: Content = []
    for item in (item for part in parts for item in part):
        if isinstance(item, str) and joined and isinstance(joined[-1], str):
            joined[-1] += item
        else:
            joined.append(item)
    return joined


# ---- JSON ----------------------------------------------------------------

def _block_json(block: Block, include_bboxes: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"label": block.category}
    if include_bboxes:
        out["bbox"] = list(block.bbox)
    match block:
        case TextBlock(content=content):
            out["content"] = _content_json(content, include_bboxes)
        case HeadingBlock(level=level, content=content):
            out["level"] = level
            out["content"] = _content_json(content, include_bboxes)
        case CodeBlock(text=text):
            out["text"] = text
        case TableBlock(latex=latex, html=html):
            out["latex"] = latex
            if html is not None:
                out["html"] = html
        case FormulaBlock(latex=latex):
            out["latex"] = latex
    if isinstance(block, TextBearing):
        if block.cut_before:
            out["cut_before"] = True
        if block.cut_after:
            out["cut_after"] = True
    return out


def _content_json(content: Content, include_bboxes: bool) -> list:
    return [item if isinstance(item, str) else _span_json(item, include_bboxes)
            for item in content]


def _span_json(span: Span, include_bboxes: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"label": span.category}
    if include_bboxes:
        out["bbox"] = list(span.bbox)
    match span:
        case FormulaSpan(text=text, latex=latex):
            out["text"] = text
            out["latex"] = latex
        case TextSpan(content=content):
            out["content"] = _content_json(content, include_bboxes)
        case HeadingSpan(level=level, content=content):
            out["level"] = level
            out["content"] = _content_json(content, include_bboxes)
    return out
