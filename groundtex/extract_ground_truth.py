"""Extract ground truth from a tagged PDF compiled with tagpdf into the
extraction document (schema.Document).

Reading order is the order of each page's blocks: they are sorted by
content-stream (MCID) position, the order LaTeX typeset the page, which
recovers visual order where struct-tree (DFS) order doesn't match it
(deferred front matter, floated figures/tables). A paragraph that other
visible content cuts on the page (a placed float, a column-bottom footnote,
an inline graphic) or that a column break parts splits at the interruption
into one block per fragment, flagged cut_after / cut_before (see
schema.TextBearing). A run-in head — a paragraph/subparagraph heading, a
theorem head — shares its line with the paragraph after it when that
paragraph opens with text: the head merges into the paragraph's block as
its opening words, a paragraph/subparagraph heading as a HeadingSpan
enclosing the head's content; a head whose reading-order successor is not a
text block (a tabular opening the paragraph, promoted to a table) stands on
its own line and stays a block of its own. A block with no page-stream MCID
has no anchor for its position and raises. A footnote block sits where
LaTeX painted the footnote body: after its column's text, before any bottom
float. The host paragraph keeps only the superscript mark (a footnote_mark
span); the body's leading label digit is annotated as a footnote_label
span. A caption is a block placed in reading order by its MCID — after its
figure, before its table.

The struct-tree walk that produces the per-page blocks lives in struct_walk;
block_build constructs each block (page grouping, run split, MCID
anchoring), and block_text assembles its text and content — a table's
cell by cell. extract_document runs the whole extraction stage: the walk and
page assembly here, then the latex post-processing (tex_macros,
tex_formulas) and the table HTML (table_html).
"""

import argparse
import html
import json
import logging
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import playa
from playa.pdftypes import ContentStream, resolve1

# The abort exceptions extract_document can raise (ExtractionError and its
# five subclasses) are re-exported here (via the redundant alias) so callers
# depend on this boundary module alone, not on where inside the extraction
# stack each exception happens to live.
from groundtex.block_build import EmittedBlock
from groundtex.block_build import FormulaPageSplitError as FormulaPageSplitError
from groundtex.block_build import (
    TableTextOutsideCellsError as TableTextOutsideCellsError,
)
from groundtex.schema import (
    Block,
    Content,
    Document,
    FormulaSpan,
    HeadingBlock,
    HeadingSpan,
    Page,
    TextBlock,
    join_content,
)
from groundtex.schema import ExtractionError as ExtractionError
from groundtex.struct_walk import SourceMappingError as SourceMappingError
from groundtex.struct_walk import StructWalker
from groundtex.struct_walk import TableSourceMissingError as TableSourceMissingError
from groundtex.table_html import TableGridError as TableGridError
from groundtex.table_html import tables_to_html
from groundtex.tex_formulas import canonicalize_formulas
from groundtex.tex_macros import MacroExpander

log = logging.getLogger("extract_ground_truth")


def extract_document(pdf: Path, source: Path | None) -> tuple[Document, Counter]:
    """The extraction stage: the document extracted from the tagged PDF,
    the author macros collected from the source tree expanded in its latex
    fields (skipped without a source tree), its formulas canonicalized and
    its tables rendered to HTML. Returns the document and the tally of
    macros left unexpanded."""
    doc = GroundTruthExtractor(pdf).extract()
    # tagpdf stores formula and table sources verbatim, including author
    # macros. The table HTML comes last: its cell formulas and the header
    # and row-span reading of each table's latex want the expanded forms.
    unexpanded = (MacroExpander.from_sources(source).expand_document(doc)
                  if source is not None else Counter())
    canonicalize_formulas(doc)
    tables_to_html(doc)
    return doc, unexpanded


class GroundTruthExtractor:
    """Walks a tagged PDF's struct tree and assembles the emitted blocks
    into pages, each in reading order, with page 1's document title
    recovered."""

    def __init__(self, pdf_path: Path):
        self.pdf_path = pdf_path

    def extract(self) -> Document:
        with playa.open(self.pdf_path) as doc:
            if doc.structure is None:
                raise ValueError(
                    f"{self.pdf_path} has no structure tree; not a tagged PDF")
            result = StructWalker.walk(doc.structure)
            if result.unknown:
                log.info("Unmapped tags skipped: %s", dict(result.unknown))

            # Bucket the emitted blocks by page, in DFS emission order.
            emitted_by_page: list[list[EmittedBlock]] = [
                [] for _ in range(len(doc.pages))]
            for eb in result.emitted:
                emitted_by_page[eb.page_idx].append(eb)
            page_blocks = [self._assemble_page(emitted)
                           for emitted in emitted_by_page]

            # Recover page 1's title (text → title) for templates that
            # leave \maketitle untagged.
            title = self._xmp_title(doc)
            if title is not None:
                self._recover_title(page_blocks[0], title)

            # The PDF is delivered next to the extraction file, so source_pdf
            # is its bare filename, not the path the extractor was given.
            return Document(self.pdf_path.name,
                            [Page(page_idx + 1, blocks)
                             for page_idx, blocks in enumerate(page_blocks)])

    # ---- reading order ----------------------------------------------------

    def _assemble_page(self, emitted: list[EmittedBlock]) -> list[Block]:
        """One page's blocks in visual reading order: sorted by
        content-stream (MCID) position — the order LaTeX typeset the page;
        the sort is stable, so blocks sharing an MCID keep their struct-tree
        (DFS) order — with each run-in head merged into the paragraph after
        it."""
        return self._merge_run_in_heads(sorted(emitted, key=self._mcid))

    @staticmethod
    def _mcid(eb: EmittedBlock) -> int:
        """The block's reading-order anchor; a block without one aborts."""
        if eb.mcid is None:
            raise ValueError(
                f"Unexpected: {eb.block.category} on page_no "
                f"{eb.page_idx + 1} has no page-stream MCID; reading-order "
                f"position can't be recovered")
        return eb.mcid

    def _merge_run_in_heads(self, ordered: list[EmittedBlock]) -> list[Block]:
        """The blocks with each run-in head merged into the paragraph block
        after it (_merged_head). The walker marks a head from the struct
        tree, where the paragraph is the head's next sibling; paint order
        can put other content between them (a tabular opening the
        paragraph, promoted to a table block, paints before the paragraph's
        text). Such a head stands on its own line and stays a block of its
        own."""
        merged: list[Block] = []
        blocks = iter(ordered)
        for eb in blocks:
            nxt = next(blocks, None) if eb.run_in else None
            if nxt is None:
                merged.append(eb.block)
            elif (isinstance(nxt.block, TextBlock)
                    and nxt.block.category == "text"):
                merged.append(self._merged_head(eb.block, nxt.block))
            else:
                merged += [eb.block, nxt.block]
        return merged

    @staticmethod
    def _merged_head(head: Block, para: TextBlock) -> TextBlock:
        """The paragraph with the run-in head as its opening text: the page
        shows the head's words and the paragraph's on one line — for a
        paragraph/subparagraph heading a HeadingSpan enclosing the head's
        content, for a theorem head plain text, as its text category
        already says. Both blocks were assembled separately; only their
        content lists are joined, so nothing crosses between their content
        items."""
        opening: Content
        if isinstance(head, HeadingBlock):
            opening = [HeadingSpan(level=head.level, content=head.content,
                                   bbox=head.bbox)]
        else:
            assert isinstance(head, TextBlock)  # a theorem head
            opening = head.content
        return replace(para, content=join_content(opening, [" "], para.content),
                       bbox=head.bbox.union(para.bbox))

    # ---- title recovery ---------------------------------------------------
    #
    # Templates that tag \maketitle emit a Title struct element, already
    # mapped to title; the rest leave the title as an ordinary text block.
    # The PDF's XMP dc:title — hyperref's \title — names the title verbatim,
    # so the page-1 text block whose text matches it is the title. Matching
    # compares normalized text (_normalize_title) and tolerates a truncated
    # dc:title: either string may be the prefix of the other.

    # Shortest normalized title or block text a match is trusted on.
    _MIN_TITLE_CHARS = 8

    @classmethod
    def _xmp_title(cls, doc: playa.Document) -> str | None:
        """The normalized XMP dc:title; None without one or when it is too
        short to match on."""
        meta = resolve1(doc.catalog.get("Metadata"))
        if not isinstance(meta, ContentStream):
            return None
        xmp = meta.buffer.decode("utf-8", "replace")
        match = (re.search(r"<dc:title>.*?<rdf:li[^>]*>(.*?)</rdf:li>", xmp, re.S)
                 or re.search(r"<dc:title>(.*?)</dc:title>", xmp, re.S))
        if match is None:
            return None
        title = cls._normalize_title(re.sub(r"<[^>]+>", "", match.group(1)))
        return title if len(title) >= cls._MIN_TITLE_CHARS else None

    @classmethod
    def _recover_title(cls, blocks: list[Block], target: str) -> None:
        """Reclassify page 1's document title, in place, from text to
        title: the first text block matching the normalized dc:title target.

        A \\\\ in \\title splits the typeset title across several text
        blocks. When the matched block covers only a prefix of the target,
        the following text blocks are consumed while the concatenation still
        matches, and the run is replaced by one title block whose content
        joins theirs with spaces and whose bbox bounds theirs."""
        for i, block in enumerate(blocks):
            first = cls._as_text_block(block)
            if first is None:
                continue
            matched = cls._matching_title_text(first, target)
            if matched is None:
                continue
            run = [first]
            combined = matched
            for nxt in map(cls._as_text_block, blocks[i + 1:]):
                if (nxt is None or combined == target
                        or not target.startswith(combined)):
                    break
                grown = combined + cls._normalize_title(
                    cls._plain_text(nxt.content, formulas_as_latex=False))
                if not cls._one_is_prefix(grown, target):
                    break
                run.append(nxt)
                combined = grown
            content, bbox = first.content, first.bbox
            for continuation in run[1:]:
                content = join_content(content, [" "], continuation.content)
                bbox = bbox.union(continuation.bbox)
            blocks[i:i + len(run)] = [
                replace(first, category="title", content=content, bbox=bbox)]
            return

    @classmethod
    def _matching_title_text(cls, block: TextBlock, target: str) -> str | None:
        """The block's normalized text when it matches the target. dc:title
        carries a formula in the title either as its LaTeX source ($\\ell $)
        or as the characters it prints, so the block matches with its text
        as printed or with each inline formula's latex in place of its
        printed characters."""
        for formulas_as_latex in (False, True):
            text = cls._normalize_title(
                cls._plain_text(block.content, formulas_as_latex))
            if (len(text) >= cls._MIN_TITLE_CHARS
                    and cls._one_is_prefix(text, target)):
                return text
        return None

    @staticmethod
    def _as_text_block(block: Block) -> TextBlock | None:
        """The block when it is a text block, else None."""
        return (block if isinstance(block, TextBlock)
                and block.category == "text" else None)

    @staticmethod
    def _normalize_title(s: str) -> str:
        """s lowercased with HTML entities resolved, keeping only ASCII
        letters and digits: whitespace, punctuation and hyphenation
        differences vanish."""
        return re.sub(r"[^a-z0-9]", "", html.unescape(s).lower())

    @staticmethod
    def _one_is_prefix(a: str, b: str) -> bool:
        return a.startswith(b) or b.startswith(a)

    @classmethod
    def _plain_text(cls, content: Content, formulas_as_latex: bool) -> str:
        """The content's characters, each inline formula as printed or,
        with formulas_as_latex, as its LaTeX source."""
        parts: list[str] = []
        for item in content:
            match item:
                case str():
                    parts.append(item)
                case FormulaSpan():
                    parts.append(item.latex if formulas_as_latex else item.text)
                case _:
                    parts.append(cls._plain_text(item.content, formulas_as_latex))
        return "".join(parts)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ap = argparse.ArgumentParser(
        prog="groundtex extract",
        description="Extract ground truth from a compiled tagged PDF.")
    ap.add_argument("pdf", type=Path, help="tagged PDF to extract from")
    ap.add_argument("--bbox", action="store_true",
                    help="emit the decorative bbox coordinates")
    ap.add_argument("--source", type=Path, metavar="DIR",
                    help="paper source tree to collect author macros from; "
                         "they are expanded in the extracted latex fields, "
                         "matching a pipeline run")
    args = ap.parse_args(argv)

    doc, unexpanded = extract_document(args.pdf, args.source)
    if unexpanded:
        log.info("Unexpanded macros: %s", dict(unexpanded))

    out_path = args.pdf.with_name("gt.json")
    out_path.write_text(json.dumps(doc.to_json(include_bboxes=args.bbox),
                                   indent=2, ensure_ascii=False))
    n = sum(len(page.blocks) for page in doc.pages)
    print(f"Wrote {n} blocks across {len(doc.pages)} pages to {out_path}")
    return 0
