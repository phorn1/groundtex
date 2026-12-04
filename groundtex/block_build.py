"""Block construction from one struct elem's content items: page grouping,
the run split at painted interruptions and column breaks, MCID anchoring,
and the cut flags pairing a cut fragment with its continuation.

StructWalker (struct_walk) decides which elements become blocks of which
category and collects each block's CI role sets (CIRoles) from tag
semantics, handing each such element over as a BlockSpec;
BlockBuilder.build turns one into finished
EmittedBlocks — one per page its content touches, further split where other
visible content paints between the block's own items or a column break
parts them — with each block's text assembled by block_text.TextAssembler.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import TypeAlias

from playa.page import Page
from playa.structure import ContentItem, Element, Tree

from groundtex.block_text import InlineSpan, SpannedText, TextAssembler
from groundtex.content_refs import CIKey, bbox_around, ci_key, ci_keys, content_items
from groundtex.page_index import PageIndex, PageIndexer, UntaggedGlyph
from groundtex.schema import (
    BBox,
    Block,
    BlockCategory,
    CodeBlock,
    ExtractionError,
    FormulaBlock,
    HeadingBlock,
    PictureBlock,
    TableBlock,
    TableCell,
    TableRows,
    TextBearing,
    TextBlock,
)

# Categories whose text is assembled from the block's CIs (the TextBearing
# blocks); a table instead assembles one text per cell. Drives text
# assembly and the run split in build() and the ancestor-suppression of
# nested text-bearing blocks in the walk.
TEXT_BEARING_CATEGORIES: set[BlockCategory] = {
    "title", "section_header", "text", "caption", "footnote", "code",
}


class FormulaPageSplitError(ExtractionError):
    """A formula's glyphs span a page break; every page it touches would carry
    the full LaTeX source. snippet is the formula source."""


class TableTextOutsideCellsError(ExtractionError):
    """A table prints text that none of its tagged cells holds: glyphs left
    untagged (a \\multirow in a p-column), or content tagged under the Table
    or a row but outside every cell. Its HTML would silently lack that text.
    snippet is the table source."""


@dataclass
class TagCell:
    """One TD/TH of a tagged table as the walk hands it to the builder: the
    cell element, its column span, the inline spans of its text, the
    number of graphics in it, the cells of the tables nested in it, and
    the content items of those graphics and tables, which the cell's own
    text skips."""
    elem: Element
    colspan: int
    spans: list[InlineSpan]
    pictures: int
    tables: list["TagRows"]
    excluded: set[CIKey]


# A tagged table's cells, row by row, as the walk hands them over.
TagRows: TypeAlias = list[list[TagCell]]


@dataclass
class CIRoles:
    """The content-item role sets one block's assembly needs, collected from
    the block elem's subtree in one scan (StructWalker._collect_ci_roles).
    excluded: CIs under descendant subtrees that emit blocks of their own;
    the block's text and MCID anchor skip them. displaced: CIs under
    descendant footnote/float subtrees — their content renders displaced
    from its anchor, so a cut they paint is marked like a foreign one.
    label: CIs of list labels (Lbl); a space separates the
    label from its body when both land on one visual line. link: CIs under
    Link subtrees; an unspaced line wrap inside one stays glued (the
    block_text line join). label_pool: the enclosing list item's pending
    Lbl CIs, prepended to the block's own content items."""
    excluded: set[CIKey] = field(default_factory=set)
    displaced: set[CIKey] = field(default_factory=set)
    label: set[CIKey] = field(default_factory=set)
    link: set[CIKey] = field(default_factory=set)
    label_pool: list[ContentItem] = field(default_factory=list)


@dataclass(frozen=True)
class BlockSpec:
    """One struct elem as the walk hands it to the builder: the category
    its blocks get, its LaTeX source (a formula's or a table's, else None),
    its CI role sets, the inline spans of a text-bearing block's text
    (empty for the other categories) and a table's tagged cells (None for
    the other categories)."""
    elem: Element
    category: BlockCategory
    latex: str | None
    roles: CIRoles
    inline_spans: list[InlineSpan]
    table_cells: TagRows | None


@dataclass(frozen=True)
class EmittedBlock:
    """A finished block with where it lands when assembled into pages. mcid
    is the block's page content-stream position, the key the page is ordered
    by (None when its content lives only in an XObject). run_in marks a
    run-in head (a paragraph/subparagraph heading, a theorem head) that
    shares its line with the paragraph after it; page assembly merges it
    into that paragraph's block."""
    page_idx: int
    block: Block
    mcid: int | None = None
    run_in: bool = False


@dataclass
class _Run:
    """One stretch of a block's page content items between two cuts
    (BlockBuilder._split_runs), built into a block of its own. marked: the
    cut opening this run gets the cut flags — a column break, or foreign or
    displaced content; False for the page's first run and for a cut by own
    in-flow content."""
    cis: list[ContentItem]
    marked: bool = False


@dataclass
class _PaintExtent:
    """Where content items paint on one page, for the table text check:
    their lowest and highest MCID and the box around those with a bbox
    (None when none has one)."""
    page: Page
    lo: int
    hi: int
    box: BBox | None

    def paints(self, glyph: UntaggedGlyph) -> bool:
        """Whether these content items paint the untagged glyph. MCIDs
        number a page's content in paint order, so a glyph painted between
        two of the items is theirs. Empty begin and end anchors paint
        nothing and leave both edges open in paint order: a glyph painted
        right before the first painted item or right after the last (a
        \\multirow head before a table's first tagged cell, a \\pmb copy
        after a formula's tagged glyph) is theirs when its center lies in
        their box."""
        around = [m for m in (glyph.prev_mcid, glyph.next_mcid) if m is not None]
        inside = [self.lo <= m <= self.hi for m in around]
        if len(inside) == 2 and all(inside):
            return True
        if not any(inside) or self.box is None:
            return False
        x = (glyph.bbox[0] + glyph.bbox[2]) / 2
        y = (glyph.bbox[1] + glyph.bbox[3]) / 2
        return self.box.x0 <= x <= self.box.x1 and self.box.y0 <= y <= self.box.y1


class BlockBuilder:
    """Builds one struct elem's finished blocks from its content items and
    CI role sets; built per document, owning the TextAssembler, the shared
    page indexes, and the structural-key index the run split consults."""

    # Column-break geometry (_is_column_break), in em of the larger font
    # involved. The continuation starts at least COLUMN_JUMP_EM above the
    # interrupted item: a full line, so a subscript or the limit under a
    # big operator never counts. The interrupted item ends within
    # COLUMN_BOTTOM_SLACK_EM of the page's last text line — the slack a
    # widow or club penalty leaves under a column TeX still filled — so a
    # mid-page author grid or a side-by-side box never counts.
    COLUMN_JUMP_EM = 1.0
    COLUMN_BOTTOM_SLACK_EM = 3.0

    def __init__(self, structure: Tree):
        # One content-stream index per page, shared with the TextAssembler:
        # fragment splitting reads glyphs and hyphens there, the run split
        # the painted MCIDs.
        self._pages = PageIndexer()
        # Builds each block's text and locates its inline spans.
        self._assembler = TextAssembler(self._pages)
        # Every content item any struct element owns; the run split ignores
        # paint runs outside this set (Artifacts). Built from the whole tree
        # up front: the run split consults every element's items while
        # visiting the first one.
        self._structural_keys = self._structural_index(structure)

    @staticmethod
    def _structural_index(structure: Tree) -> set[CIKey]:
        """The CIKeys of every content item any struct element owns."""
        return {k for kid in structure if isinstance(kid, Element)
                for k in ci_keys(kid)}

    def build(self, spec: BlockSpec) -> Iterator[EmittedBlock]:
        """Yield one struct elem's EmittedBlocks — one block per page its
        content items touch, pages ascending; a text-bearing block further
        splits where visible content contributing nothing to its text paints
        between its own items or where a column break parts them
        (_split_runs). A fragment cut by another element's content, by own
        displaced content (a footnote body, a nested float) or by a column
        break carries `cut_after: true` and its continuation
        `cut_before: true`; a cut by own in-flow content (a display formula,
        a subfigure graphic) stays unmarked. A table comes with its tagged
        cells (spec.table_cells), whose text the block's rows carry."""
        cis_by_page, own_keys = self._group_by_page(spec.elem, spec.roles)
        if not cis_by_page:
            return
        self._check_page_split(spec, cis_by_page)
        if spec.table_cells is not None:
            self._check_text_outside_cells(spec.elem, spec.table_cells, spec.latex)
        for page_idx, cis in sorted(cis_by_page.items()):
            yield from self._build_page(spec, page_idx, cis, own_keys)

    def _build_page(self, spec: BlockSpec, page_idx: int,
                    cis: list[ContentItem], own_keys: set[CIKey]
                    ) -> list[EmittedBlock]:
        """The element's blocks on one page, one per run (_split_runs). A
        built block after a marked cut gets cut_before and the block built
        before it cut_after, so the pair stays identifiable across any
        blocks emitted between them; a run building no block passes its
        mark on to the next one. Only text-bearing blocks split into
        several runs."""
        # A page holding only zero-area content items renders nothing of
        # this block: emit no block for it.
        if not any(self._nonzero_area(c) for c in cis):
            return []
        runs = [_Run(cis)]
        if self._sort_into_stream_order(cis):
            if spec.category in TEXT_BEARING_CATEGORIES:
                runs = self._split_runs(
                    cis, page_idx, own_keys, spec.roles.displaced,
                    spec.inline_spans,
                    # A tabular is one unbreakable box whose cells sit side
                    # by side: an upward jump between them is a cell
                    # boundary, never a column break.
                    column_breaks=spec.elem.type != "Table")

        built: list[EmittedBlock] = []
        marked = False
        for run in runs:
            marked = marked or run.marked
            emitted = self._build_run_block(
                spec, run.cis, page_idx,
                keep_trailing_hyphen=run is not runs[-1])
            if emitted is None:
                continue
            if marked and built:
                prev, cur = built[-1].block, emitted.block
                assert isinstance(prev, TextBearing)
                assert isinstance(cur, TextBearing)
                prev.cut_after = True
                cur.cut_before = True
            marked = False
            built.append(emitted)
        return built

    def _group_by_page(self, elem: Element, roles: CIRoles
                       ) -> tuple[dict[int, list[ContentItem]], set[CIKey]]:
        """The block's usable content items (label pool first) grouped by
        page, plus the subtree's own CIKeys — excluded descendants
        included: a cut by own in-flow content (a display formula, a
        subfigure graphic) carries no cut flags; a cut by another element's
        content or by own displaced content (roles.displaced) does."""
        cis_by_page: dict[int, list[ContentItem]] = {}
        own_keys: set[CIKey] = set()
        for ci in [*roles.label_pool, *content_items(elem)]:
            key = ci_key(ci)
            own_keys.add(key)
            if ci.bbox is None or ci.page is None:
                continue
            if key in roles.excluded:
                continue
            cis_by_page.setdefault(ci.page.page_idx, []).append(ci)
        return cis_by_page, own_keys

    def _check_page_split(self, spec: BlockSpec,
                          cis_by_page: dict[int, list[ContentItem]]) -> None:
        """A source-carrying element split by a page break would repeat its
        full LaTeX source in every page's block: raise for the block's own
        source and for every inline formula's."""
        def check(what: str, latex: str | None, cis: Iterable[ContentItem]) -> None:
            if latex is None:
                return
            inked = self._inked_pages(cis)
            if len(inked) > 1:
                raise FormulaPageSplitError(
                    f"{what} renders on pages {inked}: its LaTeX source "
                    "cannot split at the page break", snippet=latex)

        check(spec.category, spec.latex,
              (c for cs in cis_by_page.values() for c in cs))
        for sp in spec.inline_spans:
            check("inline formula", sp.latex, content_items(sp.elem))

    def _split_runs(self, cis: list[ContentItem], page_idx: int,
                    own_keys: set[CIKey], displaced: set[CIKey],
                    inline_spans: list[InlineSpan], column_breaks: bool
                    ) -> list[_Run]:
        """Split a text-bearing block's page CIs (content-stream order) into
        runs between which visible content contributing nothing to its text
        paints — an excluded descendant (display formula, subfigure graphic)
        or another element's subtree (a placed float cutting the paragraph
        on the page) — and, with column_breaks, where a column break parts
        them (_is_column_break). Each run emits as its own block with its
        own anchor, keeping text interleaved with the intervening content in
        page reading order. tagpdf numbers a page's MCIDs at shipout in
        paint order, so a cut is found by MCID comparison: a foreign MCID
        between the two items' MCIDs paints between them. A run is marked
        when the cut opening it gets the cut flags: a column break, or
        foreign or displaced content (own in-flow content stays
        unmarked)."""
        page = cis[0].page
        assert page is not None  # cis were grouped by page
        index = self._pages.index(page)
        painted = index.painted_mcids
        cuts = self._page_cuts(painted, cis, page_idx, own_keys, displaced)
        span_ranges = self._atomic_ranges(cis, inline_spans)

        runs = [_Run([cis[0]])]
        # The last own item that painted anything; an item painting nothing
        # (an empty anchor) neither cuts nor shields a cut across it, and
        # has no geometry for a column break.
        prev = cis[0]
        for i, cur in enumerate(cis[1:]):
            # The is_inflow flags of the cuts painting between prev and cur.
            between: list[bool] = []
            column_break = False
            if prev.mcid in painted and cur.mcid in painted:
                between = [is_inflow for mcid, is_inflow in cuts.items()
                           if prev.mcid < mcid < cur.mcid]
                column_break = (column_breaks
                                and self._is_column_break(prev, cur, index))
            if ((between or column_break)
                    and not any(lo <= i < hi for lo, hi in span_ranges)):
                runs.append(_Run([cur],
                                 marked=column_break or not all(between)))
            else:
                runs[-1].cis.append(cur)
            if cur.mcid in painted:
                prev = cur
        return runs

    def _is_column_break(self, prev: ContentItem, cur: ContentItem,
                         index: PageIndex) -> bool:
        """Whether cur continues prev in the next column: cur lies entirely
        to the right of prev and at least a line above it, and prev ends on
        the page's last text line — a paragraph only restarts higher up
        once its column is full. Screen space: y grows downward. False
        without glyph geometry on either side."""
        if not (self._nonzero_area(prev) and self._nonzero_area(cur)):
            return False
        assert prev.bbox is not None and cur.bbox is not None  # nonzero area
        em = max((g.size for mcid in (prev.mcid, cur.mcid)
                  for g in index.glyphs_by_mcid.get(mcid, [])), default=0.0)
        if em <= 0 or index.text_bottom is None:
            return False
        return (cur.bbox[0] >= prev.bbox[2]
                and prev.bbox[1] - cur.bbox[3] >= self.COLUMN_JUMP_EM * em
                and (index.text_bottom - prev.bbox[3]
                     <= self.COLUMN_BOTTOM_SLACK_EM * em))

    def _page_cuts(self, painted: set[int], cis: list[ContentItem], page_idx: int,
                   own_keys: set[CIKey], displaced: set[CIKey]
                   ) -> dict[int, bool]:
        """The MCIDs that can cut this block on the page: painted MCIDs
        contributing nothing to its text, restricted to content some struct
        element owns — a painted MCID the tree never references (a
        formula-interior run tagpdf numbers but attaches to no element) is
        part of the text it paints amidst, not a cut. The value is whether
        the cut is the block's own in-flow content (stays unmarked) rather
        than foreign or displaced content (gets the cut flags)."""
        contributing = {ci_key(c) for c in cis}
        inflow = own_keys - displaced
        cuts: dict[int, bool] = {}
        for mcid in painted:
            key = CIKey(page_idx, mcid)
            if key in contributing or key not in self._structural_keys:
                continue
            cuts[mcid] = key in inflow
        return cuts

    @staticmethod
    def _atomic_ranges(cis: list[ContentItem], inline_spans: list[InlineSpan]
                       ) -> list[tuple[int, int]]:
        """Each inline span's [min, max] index range in cis: a span
        (formula) is atomic — it is rendered from its LaTeX source once, so
        a cut may not fall between two of its content items even if foreign
        content paints there (a relation-broken formula straddling a
        column-bottom footnote)."""
        index = {ci_key(c): i for i, c in enumerate(cis)}
        out: list[tuple[int, int]] = []
        for sp in inline_spans:
            idxs = [index[k] for k in ci_keys(sp.elem) if k in index]
            if idxs:
                out.append((min(idxs), max(idxs)))
        return out

    def _build_run_block(self, spec: BlockSpec, run_cis: list[ContentItem],
                         page_idx: int, keep_trailing_hyphen: bool
                         ) -> EmittedBlock | None:
        """Build one run's block with its anchoring MCID. None when a
        text-bearing run carries no text characters at all (e.g. a
        float-container text wrapper holding only a graphic): no block is
        emitted."""
        bbox = bbox_around(run_cis)  # cis were collected with bbox set
        latex, table_cells = spec.latex, spec.table_cells
        block: Block
        match spec.category:
            case "picture":
                block = PictureBlock(bbox=bbox)
            case "table" if latex and table_cells is not None:
                block = TableBlock(latex=latex, bbox=bbox,
                                   rows=self._table_rows(table_cells, page_idx,
                                                         spec.roles.link))
            case "formula" if latex:
                block = FormulaBlock(latex=latex, bbox=bbox)
            case "table" | "formula":
                raise ValueError(f"{spec.category} without a LaTeX source")
            case _:
                assembled = self._assembler.assemble(
                    run_cis, self._run_spans(run_cis, spec.inline_spans),
                    page_idx, spec.roles.label, spec.roles.link,
                    keep_trailing_hyphen=keep_trailing_hyphen,
                    keep_line_breaks=spec.category == "code")
                if not assembled.text:
                    return None
                block = self._text_bearing_block(spec, assembled, bbox)
        return EmittedBlock(page_idx, block, self._anchor_mcid(run_cis))

    @staticmethod
    def _run_spans(run_cis: list[ContentItem], inline_spans: list[InlineSpan]
                   ) -> list[InlineSpan]:
        """The inline spans with content items in this run; each span goes
        to the run holding them."""
        run_keys = {ci_key(c) for c in run_cis}
        return [sp for sp in inline_spans
                if any(k in run_keys for k in ci_keys(sp.elem))]

    def _table_rows(self, cells: TagRows, page_idx: int,
                    link_keys: set[CIKey]) -> TableRows:
        """The tagged cells, row by row, each cell's text assembled like a
        paragraph's from its own content items (content-stream order) and
        inline spans."""
        rows: TableRows = []
        for row in cells:
            out: list[TableCell] = []
            for cell in row:
                cis = [ci for ci in content_items(cell.elem)
                       if ci.bbox is not None and ci_key(ci) not in cell.excluded]
                self._sort_into_stream_order(cis)
                content = (self._assembler.assemble(
                    cis, cell.spans, page_idx, set(), link_keys).content()
                    if cis else [])
                out.append(TableCell(
                    content=content, pictures=cell.pictures,
                    tables=[self._table_rows(t, page_idx, link_keys)
                            for t in cell.tables],
                    colspan=cell.colspan))
            rows.append(out)
        return rows

    def _check_text_outside_cells(self, table: Element,
                                  cells: TagRows,
                                  latex: str | None) -> None:
        """Raise when the table prints text no cell holds: a content item
        of the table outside every cell, or an untagged glyph the table
        paints (_PaintExtent.paints) that no cell formula paints — a
        formula's untagged radical signs and extensible delimiters are held
        by its latex. Hyphens are no lost text: the line-break hyphen test
        (PageIndexer) assumes horizontal lines and misses them in a rotated
        table."""
        def walk(grid: TagRows) -> Iterator[TagCell]:
            for row in grid:
                for cell in row:
                    yield cell
                    for nested in cell.tables:
                        yield from walk(nested)
        all_cells = list(walk(cells))
        in_cells = {k for cell in all_cells for k in ci_keys(cell.elem)}
        outside = "".join(ci.text or "" for ci in content_items(table)
                          if ci_key(ci) not in in_cells).strip()
        if outside:
            raise TableTextOutsideCellsError(
                f"table content tagged outside its cells: {outside[:60]!r}",
                snippet=latex)

        formula_extents = [self._paint_extents(content_items(sp.elem))
                           for cell in all_cells for sp in cell.spans
                           if sp.latex is not None]
        table_extents = self._paint_extents(content_items(table))
        for page_idx, extent in sorted(table_extents.items()):
            formulas = [f[page_idx] for f in formula_extents if page_idx in f]
            lost = "".join(
                g.text for g in self._pages.index(extent.page).untagged_glyphs
                if g.text not in ("-", "‐") and extent.paints(g)
                and not any(f.paints(g) for f in formulas))
            if lost:
                raise TableTextOutsideCellsError(
                    f"table on page {page_idx + 1} prints untagged text: "
                    f"{lost[:60]!r}", snippet=latex)

    @staticmethod
    def _paint_extents(cis: Iterable[ContentItem]) -> dict[int, _PaintExtent]:
        """Where the page content-stream items among cis paint, per page
        index."""
        by_page: dict[int, tuple[Page, list[ContentItem]]] = {}
        for ci in cis:
            if ci.page is not None and ci.mcid is not None and ci.stream is None:
                by_page.setdefault(ci.page.page_idx, (ci.page, []))[1].append(ci)
        extents: dict[int, _PaintExtent] = {}
        for page_idx, (page, page_cis) in by_page.items():
            mcids = [ci.mcid for ci in page_cis if ci.mcid is not None]
            boxed = [ci for ci in page_cis if ci.bbox is not None]
            extents[page_idx] = _PaintExtent(
                page, min(mcids), max(mcids),
                bbox_around(boxed) if boxed else None)
        return extents

    @classmethod
    def _anchor_mcid(cls, run_cis: list[ContentItem]) -> int | None:
        """The run's min page content-stream MCID: its place in LaTeX's
        typeset order. A zero-area content item (an empty marked-content
        anchor, e.g. where a display formula's struct opened before a column
        break) doesn't anchor the position unless nothing else does. None
        when the run's content lives only in an XObject."""
        stream_cis = [c for c in run_cis
                      if c.stream is None and c.mcid is not None]
        page_mcids = [c.mcid for c in stream_cis]
        anchored = [c.mcid for c in stream_cis if cls._nonzero_area(c)]
        return min(anchored or page_mcids) if page_mcids else None

    @staticmethod
    def _text_bearing_block(spec: BlockSpec, assembled: SpannedText, bbox: BBox
                            ) -> TextBlock | HeadingBlock | CodeBlock:
        """The block of a text-bearing category from its assembled text: a
        code listing keeps its raw lines, every other block carries its text
        as inline content."""
        category = spec.category
        match category:
            case "code":
                if assembled.spans:
                    raise ValueError(
                        f"inline spans in a code block: {assembled.text!r}")
                return CodeBlock(text=assembled.text, bbox=bbox)
            case "section_header":
                # Sectioning level from the tag name: section, subsection,
                # subsubsection, paragraph, subparagraph.
                return HeadingBlock(level=spec.elem.type, content=assembled.content(),
                                    bbox=bbox)
            case "title" | "text" | "caption" | "footnote":
                return TextBlock(category=category, content=assembled.content(),
                                 bbox=bbox)
        raise ValueError(f"not a text-bearing category: {category}")

    @staticmethod
    def _nonzero_area(ci: ContentItem) -> bool:
        """Whether the content item renders visible glyph geometry; a
        zero-area item is an empty marked-content anchor."""
        return (ci.bbox is not None
                and ci.bbox[2] > ci.bbox[0] and ci.bbox[3] > ci.bbox[1])

    @staticmethod
    def _sort_into_stream_order(cis: list[ContentItem]) -> bool:
        """Sort the content items by MCID, their page content-stream order,
        when all of them are page content-stream items; return whether they
        were. Text is assembled in stream order: the struct-tree order can
        lag it when TeX moved a box (a ruled float's caption typeset at the
        top of the box while its \\caption sits last in the source)."""
        if not all(c.stream is None and c.mcid is not None for c in cis):
            return False
        cis.sort(key=lambda c: c.mcid)
        return True

    def _inked_pages(self, cis: Iterable[ContentItem]) -> list[int]:
        """Sorted page indices where these content items render visible glyph
        geometry."""
        return sorted({c.page.page_idx for c in cis
                       if c.page is not None and self._nonzero_area(c)})
