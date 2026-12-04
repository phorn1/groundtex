"""Depth-first walk of a tagpdf struct tree into flat, DFS-ordered emission
lists. GroundTruthExtractor (extract_ground_truth) assembles the result into
pages; this module owns the tag → category mapping and the inherited-context
state types that only the walk needs. Each element that becomes blocks is
handed to block_build.BlockBuilder, which constructs the finished blocks
(page grouping, run split, MCID anchoring, text assembly), together
with the block's inline spans — inline formulas, sub/superscripts, footnote
marks — collected from its subtree as InlineSpan records, and a table's
tagged cells as TagCell records.
"""

import re
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Literal

from playa.pdftypes import ContentStream, PSLiteral, literal_name, resolve1
from playa.structure import ContentItem, Element, Tree

from groundtex.block_build import (
    TEXT_BEARING_CATEGORIES,
    BlockBuilder,
    BlockSpec,
    CIRoles,
    EmittedBlock,
    TagCell,
    TagRows,
)
from groundtex.block_text import InlineSpan
from groundtex.content_refs import ci_key, ci_keys, content_items
from groundtex.schema import BlockCategory, ExtractionError, TextSpanCategory
from groundtex.table_source import SOURCE_WRAPPER_TAG, decode_sources


class SourceMappingError(ExtractionError):
    """A source-NonStruct's embedded tabular-source count does not match the
    number of auto-Tables it owns, so per-table source assignment would be
    ambiguous: misattributed ground truth. snippet is the first source's
    opening line."""


class TableSourceMissingError(ExtractionError):
    """An auto-Table grid in a float with a caption carries no source: the
    wrap did not reach its tabular (a table package other than tabular, a
    tabular in a macro argument, a source the parser misreads), so the
    table would emit as one text block. snippet is the table's text."""


@dataclass
class TabularSources:
    """A source-NonStruct wrapper's decoded tabular sources, handed to the
    auto-Tables below one at a time in DFS order (mirroring LaTeX source
    order)."""
    sources: list[str]
    consumed: int = 0

    @property
    def snippet(self) -> str | None:
        """First source's opening line, for an error report."""
        return self.sources[0].splitlines()[0] if self.sources else None

    @property
    def drained(self) -> bool:
        return self.consumed >= len(self.sources)

    def mismatch(self, owned: str) -> SourceMappingError:
        """The wrapper's source count disagrees with its Table count."""
        return SourceMappingError(
            f"source-NonStruct carries {len(self.sources)} tabular "
            f"source(s) but owns {owned} Table(s)", snippet=self.snippet)

    def consume(self) -> str:
        """Hand out the next source; raise once the Tables outnumber sources."""
        if self.drained:
            raise self.mismatch(f"at least {self.consumed + 1}")
        source = self.sources[self.consumed]
        self.consumed += 1
        return source


@dataclass
class ItemLabel:
    """A list item's Lbl content items ("•", "1.", …), handed down from the LI
    container; the first text-bearing block below takes them and prepends
    them to its own content items."""
    cis: list[ContentItem]
    taken: bool = False

    def take(self) -> list[ContentItem]:
        """The label's content items for the first caller; empty after."""
        if self.taken:
            return []
        self.taken = True
        return self.cis


@dataclass(frozen=True)
class VisitContext:
    """Context inherited down the struct-tree DFS. suppress_text: the nearest
    block ancestor is text-bearing. wrapper: innermost source-NonStruct's
    tabular sources. in_theorem: inside a theorem-like environment, whose
    Caption is the theorem head and emits as text. in_block: inside
    any emitted block's subtree, text-bearing or not (Figure, display
    Formula), where stranded container content must not emit blocks
    of its own. label: the enclosing list item's pending Lbl content items.
    in_captioned_float: inside a float whose subtree holds a Caption.
    next_opens_paragraph: the element's next sibling is a text-unit whose
    first element is text, so a run-in head here (a theorem head, a
    paragraph/subparagraph heading) shares its line with that paragraph's
    first line; set per element by _visit_children, not inherited."""
    suppress_text: bool = False
    wrapper: TabularSources | None = None
    in_theorem: bool = False
    in_block: bool = False
    label: ItemLabel | None = None
    in_captioned_float: bool = False
    next_opens_paragraph: bool = False

    def replace(self, **changes) -> "VisitContext":
        return replace(self, **changes)


@dataclass
class WalkResult:
    """Output of one struct-tree walk, in DFS order, for GroundTruthExtractor to
    assemble into pages. emitted holds the blocks; unknown tallies the
    unmapped tags."""
    emitted: list[EmittedBlock]
    unknown: Counter


class StructWalker:
    """Depth-first walk of the tagpdf struct tree, producing flat DFS-ordered
    emission lists. GroundTruthExtractor assembles them into pages. walk() is
    the entry point; an instance holds one document's walk state."""

    HEADING_TAGS = {"section", "subsection", "subsubsection", "paragraph", "subparagraph"}

    # Sectioning levels LaTeX sets as run-in heads: the heading text opens
    # the first line of the paragraph that follows it.
    RUN_IN_HEADING_TAGS = {"paragraph", "subparagraph"}

    # tagpdf tag → block category for the tags _visit_block handles. Caption
    # (caption, or text under theorem-like), footnote (footnote) and display
    # Formula (formula) dispatch in visit().
    BLOCK_KIND: dict[str, BlockCategory] = {
        "Title": "title",
        "text": "text",
        "verbatim": "code",
        "codeline": "code",
        "Table": "table",
        "Figure": "picture",
        **{tag: "section_header" for tag in HEADING_TAGS},
    }

    # Inline tags that become spans in their host block's content.
    # footnotemark is the superscript reference in the running text; footnotelabel
    # is the leading mark of the footnote body at the column bottom.
    SPAN_KIND: dict[str, TextSpanCategory] = {
        "footnotemark": "footnote_mark",
        "footnotelabel": "footnote_label",
    }

    # Span class (\textsubscript / \textsuperscript) → category of the
    # script span. A script span may enclose further spans (a formula or
    # footnote mark set as a superscript), which nest inside the script's
    # content.
    SCRIPT_KIND: dict[str, TextSpanCategory] = {"sub": "subscript", "sup": "superscript"}

    # A control word with `@` in its name (\@citeb, \t@loc@notes) marks a
    # formula source as class or package code: math the class prints itself
    # (an affiliation or citation mark, a footnote symbol), never author math.
    AT_CONTROL_WORD = re.compile(r"\\[A-Za-z]*@[A-Za-z]")
    # Class math that is one superscript group: `$^{…}$` or `$\!^{…}$`.
    SUPERSCRIPT_GROUP = re.compile(r"\$(\\! *)?\^\{.*\}\$", re.DOTALL)

    # Reference (citation marker) stays as plain text in the host block — no
    # span for citation. Subtree contributes no annotations.
    SPAN_HIDE_TAGS = {"Reference"}

    # Tags whose subtree is one block; descendants are not emitted.
    LEAF_BLOCK_TAGS = {"Table"}

    # Tags whose subtree emits blocks of its own; a host block's text, spans
    # and MCID anchor skip their content items.
    OWNED_SUBTREE_TAGS = {"footnote", "Table", "Figure", "float"}

    # A list item's label element, as tagpdf's Lbl or latex-lab's raw
    # itemlabel.
    LABEL_TAGS = {"Lbl", "itemlabel"}

    @classmethod
    def walk(cls, structure: Tree) -> WalkResult:
        """Walk one document's struct tree into its DFS-ordered blocks."""
        walker = cls(structure)
        for kid in structure:
            if isinstance(kid, Element):
                walker.visit(kid, VisitContext())
        return WalkResult(walker._emitted, walker._unknown)

    def __init__(self, structure: Tree) -> None:
        # Constructs each element's finished blocks (page grouping, run
        # split, MCID anchoring, text assembly); built per document so its
        # structural-MCID index always matches the tree being walked.
        self._builder = BlockBuilder(structure)
        # Attribute classes by name; latex-lab marks a \multicolumn cell
        # with one carrying its ColSpan.
        class_map = resolve1(structure.props.get("ClassMap"))
        self._class_map: dict = class_map if isinstance(class_map, dict) else {}
        self._unknown: Counter = Counter()
        # Emitted blocks in struct-tree DFS order, one per block per page it
        # touches; GroundTruthExtractor assembles them into pages.
        self._emitted: list[EmittedBlock] = []

    # ---- traversal -------------------------------------------------------

    def visit(self, elem: Element, ctx: VisitContext) -> None:
        """Dispatch one struct elem to the handler for its role and recurse.
        Inherited context is VisitContext; each handler passes ctx.replace(...)
        for the fields it changes."""
        if elem.type == SOURCE_WRAPPER_TAG:
            self._visit_source_wrapper(elem, ctx)
        elif elem.type == "Caption":
            self._visit_caption(elem, ctx)
        elif elem.type in ("LI", "item"):
            self._visit_list_item(elem, ctx)
        elif elem.type == "float":
            self._visit_float(elem, ctx)
        elif elem.type == "theorem-like":
            self._visit_theorem(elem, ctx)
        elif elem.type == "footnote":
            self._visit_footnote(elem, ctx)
        elif self._is_display_formula(elem):
            self._visit_block(elem, ctx, "formula")
        elif elem.type in self.BLOCK_KIND:
            self._visit_block(elem, ctx, self.BLOCK_KIND[elem.type])
        else:
            self._visit_container(elem, ctx)

    def _visit_children(self, elem: Element, ctx: VisitContext,
                        skip: Collection[str] = ()) -> None:
        """Visit the element children in order, each knowing whether its
        next sibling opens a paragraph; children of a type in skip are not
        visited."""
        kids = [kid for kid in elem
                if isinstance(kid, Element) and kid.type not in skip]
        for kid, nxt in zip(kids, [*kids[1:], None]):
            self.visit(kid, ctx.replace(
                next_opens_paragraph=self._opens_paragraph(nxt)))

    @staticmethod
    def _opens_paragraph(elem: Element | None) -> bool:
        """Whether elem is a text-unit (latex-lab's paragraph container)
        whose first element is a text paragraph with content. An empty text
        element stands before a body that opens with a display formula or a
        list, which starts on a line of its own."""
        if elem is None or elem.type != "text-unit":
            return False
        first = next((kid for kid in elem if isinstance(kid, Element)), None)
        return first is not None and first.type == "text" and any(True for _ in first)

    def _visit_source_wrapper(self, elem: Element, ctx: VisitContext) -> None:
        """Pipeline-injected wrapper around tabulars: emits nothing itself; the
        auto-Tables below consume its sources one at a time in DFS order, which
        mirrors LaTeX source order. A source left over after the subtree means a
        misattribution, so the run aborts."""
        payload = self._af_source(elem)
        if payload is None:
            self._visit_children(elem, ctx)
            return
        wrapper = TabularSources(decode_sources(payload))
        self._visit_children(elem, ctx.replace(wrapper=wrapper))
        if not wrapper.drained:
            raise wrapper.mismatch(str(wrapper.consumed))

    def _visit_caption(self, elem: Element, ctx: VisitContext) -> None:
        """Caption block: category caption; a theorem head emits as
        text, run-in when the theorem body opens with a paragraph.
        Placed in reading order by its content-stream (MCID) position."""
        if not ctx.suppress_text:
            if ctx.in_theorem:
                self._emit(elem, "text",
                           run_in=ctx.next_opens_paragraph)
            else:
                self._emit(elem, "caption")
        self._visit_children(elem, ctx.replace(suppress_text=True))

    def _visit_theorem(self, elem: Element, ctx: VisitContext) -> None:
        """amsthm environment: tagpdf tags the theorem head ("Theorem 3.1
        (…).") as a Caption; it emits as body text (_visit_caption)."""
        self._visit_children(elem, ctx.replace(in_theorem=True))

    def _visit_footnote(self, elem: Element, ctx: VisitContext) -> None:
        """Footnote body: emits even under a text-bearing ancestor — the host
        block's text skips this subtree's CIs. Its MCID places it where LaTeX
        painted it: after its column's text, before any bottom float."""
        self._emit(elem, "footnote")
        self._visit_children(elem, ctx.replace(suppress_text=True))

    def _visit_list_item(self, elem: Element, ctx: VisitContext) -> None:
        """List item: a container, not a block — its nested text and Formula
        children emit individually, keeping prose and display equations in
        typeset order. The direct Lbl child's content items ride down the
        context; the first text-bearing block below prepends them as its
        label, so the Lbl subtree itself is not visited. Nested list items
        carry their own Lbl, so a label never crosses items. latex-lab
        tagging emits the raw tags item/itemlabel, rolemapped to LI/Lbl."""
        if ctx.suppress_text:
            # The item's text belongs to a text-bearing ancestor block (a
            # text-only float holding a list); the Lbl CIs are already in
            # that block's text.
            self._visit_children(elem, ctx)
            return
        label_cis: list[ContentItem] = []
        for kid in elem:
            if isinstance(kid, Element) and kid.type in self.LABEL_TAGS:
                label_cis.extend(content_items(kid))
        label = ItemLabel(label_cis) if label_cis else None
        self._visit_children(elem, ctx.replace(label=label),
                             skip=self.LABEL_TAGS)
        if label is not None and not label.taken:
            raise ValueError(
                "list item Lbl found no text-bearing block to attach to")

    def _visit_block(self, elem: Element, ctx: VisitContext,
                     category: BlockCategory) -> None:
        """A tag mapped to a block category: emit one block per page it
        touches, then descend with the context its children inherit."""
        category, latex = self._resolve_source(elem, ctx, category)

        # A text-bearing block nested inside another is noise — the outer block
        # covers the same CIs. Figure/Table/display Formula emit regardless:
        # they may sit in a text-bearing block, but the host's text skips their
        # CIs (excluded in _collect_ci_roles).
        if not (category in TEXT_BEARING_CATEGORIES and ctx.suppress_text):
            label = ctx.label if category in TEXT_BEARING_CATEGORIES else None
            run_in = (elem.type in self.RUN_IN_HEADING_TAGS
                      and ctx.next_opens_paragraph)
            self._emit(elem, category, latex, label, run_in)

        if elem.type in self.LEAF_BLOCK_TAGS:
            return
        self._visit_children(elem, ctx.replace(
            suppress_text=category in TEXT_BEARING_CATEGORIES,
            in_block=True))

    def _resolve_source(self, elem: Element, ctx: VisitContext,
                        category: BlockCategory
                        ) -> tuple[BlockCategory, str | None]:
        """The block's category and LaTeX source: display formulas carry
        their own /AF; tables consume the next source from the enclosing
        NonStruct wrapper. An auto-Table left without any source raises when
        it is a grid (two rows and two columns or more, no graphic) in a
        float with a caption; any other is a layout tabular (author block,
        image grid, figure labels) and demotes to text so its cell text emits
        instead of a sourceless table."""
        latex = None
        if category in ("formula", "table"):
            latex = self._af_source(elem)
        if category == "table":
            if ctx.wrapper is not None:
                source = ctx.wrapper.consume()  # raises once Tables > sources
                if latex is None:
                    latex = source
            if latex is None:
                if ctx.in_captioned_float:
                    rows = [d for d in elem.find_all() if isinstance(d, Element) and d.type == "TR"]
                    columns = max((sum(isinstance(k, Element) and k.type in ("TD", "TH") for k in row)
                                   for row in rows), default=0)
                    graphic = any(isinstance(d, Element) and d.type == "Figure" for d in elem.find_all())
                    if len(rows) >= 2 and columns >= 2 and not graphic:
                        text = " ".join(ci.text for ci in content_items(elem))
                        raise TableSourceMissingError(
                            "Table without a source in a captioned float",
                            snippet=" ".join(text.split())[:200])
                category = "text"
        return category, latex

    def _visit_float(self, elem: Element, ctx: VisitContext) -> None:
        """Placed float subtree. A float with no Figure, Table or Caption
        below is a text-only float (a notice box, an algorithm environment):
        one text block per page, placed in reading order by MCID, emitted
        even under a text-bearing ancestor — the host block's text skips
        float CIs (excluded in _collect_ci_roles). Any other float only descends, with
        suppression lifted because the subtree owns its content even under a
        text-bearing ancestor (a float opened mid-paragraph nests inside the
        text elem)."""
        if not any(isinstance(d, Element)
                   and d.type in ("Figure", "Table", "Caption")
                   for d in elem.find_all()):
            self._emit(elem, "text")
            self._visit_children(elem, ctx.replace(suppress_text=True,
                                                   in_block=True))
            return
        captioned = ctx.in_captioned_float or any(
            isinstance(d, Element) and d.type == "Caption" for d in elem.find_all())
        self._visit_children(elem, ctx.replace(suppress_text=False, in_block=False,
                                               in_captioned_float=captioned))

    def _visit_container(self, elem: Element, ctx: VisitContext) -> None:
        """A tag that emits no block of its own: an inline span (emitted inside
        its host block via _collect_inline_spans) or a genuinely unknown tag.
        Only its subtree is walked."""
        if (self._span_kind(elem) is None
                and elem.type not in self.SPAN_HIDE_TAGS):
            self._unknown[elem.type] += 1
        direct = [kid for kid in elem if isinstance(kid, ContentItem)]
        if not ctx.suppress_text and not ctx.in_block and direct:
            # Stranded content at block level: an inline or unmapped element
            # holding content items directly, with no block ancestor to collect
            # them (\centerline typesets outside the paragraph hooks, so its
            # \emph lands as an Em directly under Document). Emit the subtree
            # as one text block, placed in reading order by MCID. An element
            # with descendants that visit() hands to a block handler (Document,
            # Sect, a text-unit holding paragraphs) strands content only when
            # a direct content item carries text; one holding only empty
            # anchors or graphics is walked like any container.
            holds_blocks = elem.find(lambda d: isinstance(d, Element) and (
                d.type in self.BLOCK_KIND
                or d.type in ("Caption", "LI", "item", "float", "theorem-like",
                              "footnote")
                or self._is_display_formula(d))) is not None
            if not holds_blocks or any(ci.text.strip() for ci in direct):
                self._emit(elem, "text")
                self._visit_children(elem, ctx.replace(suppress_text=True,
                                                       in_block=True))
                return
        self._visit_children(elem, ctx)

    # ---- block construction ---------------------------------------------

    def _emit(self, elem: Element, category: BlockCategory, latex: str | None = None,
              label: ItemLabel | None = None, run_in: bool = False) -> None:
        """Collect the elem's CI role sets and inline spans, have the
        BlockBuilder build its blocks and add them to the emission list.
        label is the enclosing list item's pending Lbl; the first block
        emitted with one takes and prepends its content items. run_in marks
        the block as a run-in head: its text shares a line with the first
        line of the paragraph that follows it in reading order."""
        label_pool = label.take() if label is not None else []
        blocks = list(self._builder.build(BlockSpec(
            elem, category, latex,
            roles=self._collect_ci_roles(elem, label_pool),
            inline_spans=(self._collect_inline_spans(elem)
                          if category in TEXT_BEARING_CATEGORIES else []),
            table_cells=self._tag_cells(elem) if category == "table" else None)))
        if run_in:
            # An empty head (\paragraph{} as a paragraph break) builds no
            # block; there is nothing to mark.
            if len(blocks) > 1:
                raise ValueError(
                    f"run-in head built {len(blocks)} blocks; expected at most one")
            if blocks:
                blocks[0] = replace(blocks[0], run_in=True)
        self._emitted.extend(blocks)

    def _collect_ci_roles(self, elem: Element,
                          label_pool: list[ContentItem]) -> CIRoles:
        """Scan the block elem's subtree once for the CI role sets its
        assembly needs; label_pool is the enclosing list item's Lbl content
        items this block took (empty when it took none). CIs
        under a descendant footnote, Table, Figure, float, or display
        Formula belong to that subtree's own blocks, not to this block's
        text — nor to its MCID anchor: a subfigure label paragraph must
        anchor at its own text, not at the graphic placed before it. A leaf
        block's subtree emits nothing of its own, so the leaf keeps every
        descendant CI (an includegraphics-only tabular has no others)."""
        roles = CIRoles()
        # find_all yields the block's direct content items too, not just
        # descendant elements.
        for d in elem.find_all():
            if not isinstance(d, Element):
                continue
            if (elem.type not in self.LEAF_BLOCK_TAGS
                    and (d.type in self.OWNED_SUBTREE_TAGS
                         or self._is_display_formula(d))):
                for ci in content_items(d):
                    key = ci_key(ci)
                    roles.excluded.add(key)
                    if d.type in ("footnote", "float"):
                        roles.displaced.add(key)
            if (d.type in self.LABEL_TAGS
                    and getattr(d.parent, "type", None) != "Caption"):
                # A Caption's own Lbl numbers the caption ("Remark 1.1");
                # it runs straight into the following punctuation.
                roles.label.update(ci_keys(d))
            if d.type == "Link":
                roles.link.update(ci_keys(d))

        # The list item's label CIs ("•", "1.", …) join this block's own.
        # Only the last text-carrying CI gets the label-to-body separator
        # space (a label often ends with an empty marked-content anchor).
        roles.label_pool = label_pool
        last = next((ci for ci in reversed(label_pool)
                     if (ci.text or "").strip()), None)
        if last is not None:
            roles.label.add(ci_key(last))
        return roles

    # ---- table cells ----------------------------------------------------

    def _tag_cells(self, table: Element) -> TagRows:
        """The table's cells as latex-lab tags them: one row per TR, one
        cell per TD/TH, in alignment order. latex-lab pads a short row with
        empty cells, so every row covers the full width."""
        return [[self._tag_cell(cell) for cell in row
                 if isinstance(cell, Element) and cell.type in ("TD", "TH")]
                for row in table
                if isinstance(row, Element) and row.type == "TR"]

    def _tag_cell(self, cell: Element) -> TagCell:
        """One cell with its inline spans and column span. Its outermost
        Figures are graphics and its outermost Tables nested tabulars; their
        content items stay out of the cell's own text."""
        pictures: list[Element] = []
        tables: list[Element] = []

        def walk(e: Element) -> None:
            for kid in e:
                if not isinstance(kid, Element):
                    continue
                if kid.type == "Figure":
                    pictures.append(kid)
                elif kid.type == "Table":
                    tables.append(kid)
                else:
                    walk(kid)
        walk(cell)
        return TagCell(
            elem=cell, colspan=self._colspan(cell),
            spans=self._collect_inline_spans(cell), pictures=len(pictures),
            tables=[self._tag_cells(t) for t in tables],
            excluded={k for e in [*pictures, *tables] for k in ci_keys(e)})

    def _colspan(self, cell: Element) -> int:
        """The ColSpan of the cell's attribute classes; 1 without one.
        latex-lab sets no RowSpan on its own (it needs an explicit
        table/multirow), so a cell carrying one is not expected."""
        classes = resolve1(cell.props.get("C"))
        colspan = 1
        for name in classes if isinstance(classes, list) else [classes]:
            name = resolve1(name)
            if not isinstance(name, PSLiteral):
                continue  # a revision number
            attrs = resolve1(self._class_map.get(literal_name(name)))
            if not isinstance(attrs, dict):
                continue
            if "RowSpan" in attrs:
                raise ValueError(f"tagged table cell with a RowSpan: {attrs}")
            if "ColSpan" in attrs:
                colspan = int(attrs["ColSpan"])
        return colspan

    # ---- inline-span discovery ------------------------------------------

    def _collect_inline_spans(self, block_elem: Element) -> list[InlineSpan]:
        """Descendant struct elements that become spans in the block's
        content, in struct-tree DFS order; a formula span carries
        its /AF latex source. A formula or footnote mark contributes no further
        spans from its subtree; a script span does (a \\thanks mark or a
        formula set in \\textsuperscript), so those inner entries nest inside
        the script's. Subtrees under SPAN_HIDE_TAGS contribute nothing
        (citation markers stay as plain text in the line). A formula whose
        source is class code has no LaTeX to carry: it becomes a superscript
        span when it is one superscript group, plain text otherwise."""
        out: list[InlineSpan] = []

        def walk(e: Element) -> None:
            for kid in e:
                if not isinstance(kid, Element):
                    continue
                if kid.type in self.SPAN_HIDE_TAGS:
                    continue
                # Spans inside an owned subtree belong to that subtree's own
                # blocks, not to the host block.
                if kid.type in self.OWNED_SUBTREE_TAGS:
                    continue
                kind = self._span_kind(kid)
                latex = self._af_source(kid) if kind == "formula" else None
                if latex is not None and self.AT_CONTROL_WORD.search(latex):
                    kind = ("superscript" if self.SUPERSCRIPT_GROUP.fullmatch(latex)
                            else None)
                    latex = None
                if kind is not None:
                    out.append(InlineSpan(kind, kid, latex))
                    if kind not in self.SCRIPT_KIND.values():
                        continue
                walk(kid)

        walk(block_elem)
        return out

    # ---- helpers --------------------------------------------------------

    @staticmethod
    def _is_display_formula(elem: Element) -> bool:
        """Whether elem is a display Formula, a formula block; a Formula
        without a class is inline, a span in its host block."""
        return elem.type == "Formula" and elem.class_name == "display"

    def _span_kind(self, elem: Element
                   ) -> Literal["formula"] | TextSpanCategory | None:
        """Inline kind of an element: formula for an inline Formula,
        SCRIPT_KIND for a sub/sup Span, SPAN_KIND for the footnote marks;
        None for everything else."""
        if elem.type == "Formula":
            return None if self._is_display_formula(elem) else "formula"
        if elem.type == "Span":
            return self.SCRIPT_KIND.get(elem.class_name or "")
        return self.SPAN_KIND.get(elem.type)

    @staticmethod
    def _af_source(elem: Element) -> str | None:
        """Read /AF Source from a struct elem (FileSpec → /EF → stream)."""
        af = resolve1(elem.props.get("AF"))
        if not isinstance(af, list):
            return None
        for af_ref in af:
            fs = resolve1(af_ref)
            if not isinstance(fs, dict):
                continue
            rel = fs.get("AFRelationship")
            if rel is None or literal_name(rel) != "Source":
                continue
            ef = resolve1(fs.get("EF"))
            if not isinstance(ef, dict):
                continue
            stream = resolve1(ef.get("UF") or ef.get("F"))
            if not isinstance(stream, ContentStream):
                continue
            return stream.buffer.decode("utf-8", errors="replace")
        return None
