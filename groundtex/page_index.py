"""Per-page content-stream indexes, built lazily and cached per document.
One PageIndex serves two consumers: text assembly (block_text) reads the
glyph and hyphen fields for fragment splitting, block construction
(block_build) reads the painted MCIDs and the text bottom for the run split
and the untagged glyphs for the table check."""

from dataclasses import dataclass
from typing import NamedTuple

from playa.content import ImageObject, PathObject, TextObject, XObjectObject
from playa.page import Page
from playa.pdftypes import Rect


class UntaggedGlyph(NamedTuple):
    """A visible glyph painted outside any MCID-numbered section, placed
    in paint order by the painted MCIDs around it: the one painted last
    before it and the one painted first after it (None at either end of
    the page)."""
    text: str
    bbox: Rect
    prev_mcid: int | None
    next_mcid: int | None


@dataclass
class PageIndex:
    """One page's content-stream index, built in a single pass
    (PageIndexer.index). glyphs_by_mcid keeps the glyph objects alive, so
    the id()s in hyphen_after stay unambiguous."""
    # Glyphs grouped by MCID, finalized: each keeps its own font and bbox.
    glyphs_by_mcid: dict[int, list]
    # id()s of glyphs directly followed by an untagged hyphen glyph on the
    # same line (a discretionary line-break hyphen tagpdf leaves as an
    # Artifact).
    hyphen_after: set[int]
    # MCIDs whose sections draw something: a glyph, or an image, path or
    # form XObject with a nonzero bbox. An MCID absent here is an empty
    # marked-content anchor.
    painted_mcids: set[int]
    # Lowest edge (max y; screen space, y grows downward) of any glyph
    # carrying an MCID: the page's last text line, where a paragraph's
    # first fragment ends at a column break. None on a page without such
    # glyphs.
    text_bottom: float | None
    # Glyphs with visible text outside any MCID-numbered section, in paint
    # order: page furniture, glyphs a formula draws outside its tagged
    # content (radical signs, extensible delimiters), and whatever tagging
    # left untagged. Line-break hyphens go to hyphen_after instead.
    untagged_glyphs: list[UntaggedGlyph]


class PageIndexer:
    """Builds and caches one PageIndex per page. Iterates each page's own
    content stream only — page.glyphs recurses into Form XObjects, whose
    separate MCID numbering collides with the page's."""

    def __init__(self) -> None:
        self._by_page: dict[int, PageIndex] = {}

    def index(self, page: Page) -> PageIndex:
        cached = self._by_page.get(page.page_idx)
        if cached is None:
            cached = self._build(page)
            self._by_page[page.page_idx] = cached
        return cached

    @staticmethod
    def _build(page: Page) -> PageIndex:
        glyphs_by_mcid: dict[int, list] = {}
        hyphen_after: set[int] = set()
        painted_mcids: set[int] = set()
        text_bottom: float | None = None
        untagged_glyphs: list[UntaggedGlyph] = []
        # The MCID painted last, and the untagged glyphs (text, bbox) painted
        # since, which wait for the next painted MCID.
        last_mcid: int | None = None
        pending: list[tuple[str, Rect]] = []

        def flush(next_mcid: int | None) -> None:
            untagged_glyphs.extend(UntaggedGlyph(text, bbox, last_mcid, next_mcid)
                                   for text, bbox in pending)
            pending.clear()

        def paint(mcid: int) -> None:
            nonlocal last_mcid
            painted_mcids.add(mcid)
            flush(mcid)
            last_mcid = mcid

        prev = None
        for obj in page:
            if isinstance(obj, (ImageObject, PathObject, XObjectObject)):
                bbox = obj.bbox
                if (obj.mcid is not None and bbox is not None
                        and bbox[2] > bbox[0] and bbox[3] > bbox[1]):
                    paint(obj.mcid)
                continue
            if not isinstance(obj, TextObject):
                continue
            for g in obj:
                if g.bbox is None:
                    continue
                if g.mcid is not None:
                    # A glyph reads its font, and so its bbox, from the
                    # graphics state the parse keeps updating: finalize
                    # freezes it before the glyph is kept.
                    g.finalize()
                    glyphs_by_mcid.setdefault(g.mcid, []).append(g)
                    paint(g.mcid)
                    prev = g
                    text_bottom = (g.bbox[3] if text_bottom is None
                                   else max(text_bottom, g.bbox[3]))
                elif (g.text == "-" and prev is not None
                        and g.bbox[1] < prev.bbox[3]
                        and g.bbox[3] > prev.bbox[1]):
                    hyphen_after.add(id(prev))
                elif g.text and g.text.strip():
                    pending.append((g.text, g.bbox))
        flush(None)
        return PageIndex(glyphs_by_mcid, hyphen_after, painted_mcids,
                         text_bottom, untagged_glyphs)
