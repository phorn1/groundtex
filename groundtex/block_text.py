"""Block text and inline content assembly from a block's content items.

StructWalker (struct_walk) hands TextAssembler one block's content items and
InlineSpan records; assemble() returns a SpannedText: the block's plain text
— content items split into per-visual-line fragments, clustered into lines,
joined line by line — with each inline span located in it by [start, end)
character offsets (LocatedSpan). The text is what the page shows; every
inline construct (formula, sub/superscript, footnote mark) is described by
its located span, never by markup in the text. Bold and italic runs are
located spans too, found from the fonts of the glyphs painting the text
(_Emphasis). Two spans of a block are disjoint or nested (a formula inside
a superscript), never partially overlapping. SpannedText.content() turns
text and offsets into the block's `content` list, where each span stands in
place of its characters.

TextAssembler is built per document and splits content items into
fragments from the shared page index; a _LineJoiner, built per block, joins
one block's fragments into its text.

Spacing is read, not reconstructed, wherever the PDF records it: LuaLaTeX
tagging paints interword spaces as real tagged glyphs, line ends included,
so ci.text carries nearly all of a block's whitespace and the assembly
keeps it as-is. Heuristics decide only the boundaries where no glyph
records an answer — a line join without recorded whitespace (a wrapped URL
or a hyphenated word stays glued; a mid-paragraph hard break gets the
space TeX swallowed), large gaps within or between content items with no
glyph (inter-formula glue, a \\quad after a heading number), and a
recorded space a negative kern overprints.
"""

import re
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import groupby
from typing import Literal, NamedTuple, TypeVar

from playa.content import GlyphObject
from playa.structure import ContentItem, Element

from groundtex.content_refs import (
    CIKey,
    bbox_around,
    bound_box,
    ci_key,
    ci_keys,
    content_items,
)
from groundtex.page_index import PageIndexer
from groundtex.schema import (
    BBox,
    Content,
    FormulaSpan,
    Span,
    TextSpan,
    TextSpanCategory,
)

# Glyphless gap in em above which two runs on one line are separated by a
# space — within a content item (TextAssembler._split_at_gaps) and between
# fragments (_LineJoiner._gap_space). It sits just under a \quad, the
# canonical heading separator.
INTRA_LINE_GAP_EM = 0.9


class Band(NamedTuple):
    """Baseline band of one line's worth of glyphs: the y-range of their
    baselines and the largest font size involved — or a bbox y-range with
    size 0 when no glyphs are known. Line clustering measures band-to-band
    gaps against the font size (_cluster_lines)."""
    lo: float
    hi: float
    size: float

    @classmethod
    def of_glyphs(cls, glyphs: list) -> "Band":
        baselines = [g.origin[1] for g in glyphs]
        return cls(min(baselines), max(baselines),
                   max(g.size for g in glyphs))


class XSpan(NamedTuple):
    """Horizontal extent on one line: first glyph's origin to last glyph's
    origin plus advance — or the bbox x-range when no glyphs are known. The
    gap between adjacent extents decides the glyphless-gap space
    (_LineJoiner._gap_space)."""
    x0: float
    x1: float

    @classmethod
    def of_glyphs(cls, glyphs: list) -> "XSpan":
        return cls(min(g.origin[0] for g in glyphs),
                   max(g.origin[0] + g.displacement[0] for g in glyphs))


@dataclass(frozen=True)
class InlineSpan:
    """A descendant struct element that becomes a span in its host block's
    content; kind is the span's category. latex is the /AF source of a
    formula span, None for the other kinds."""
    kind: Literal["formula"] | TextSpanCategory
    elem: Element
    latex: str | None = None


@dataclass(frozen=True)
class LocatedSpan:
    """A span located in its block's text: text[start:end] are the span's
    characters, bbox bounds them on the page. latex is a formula's
    source, None for the other kinds."""
    kind: Literal["formula"] | TextSpanCategory
    bbox: BBox
    start: int
    end: int
    latex: str | None = None


@dataclass
class SpannedText:
    """A block's assembled text together with its located inline spans, in
    text order with an enclosing span before the spans nested in it, and
    its bold and italic runs, a bold run before an italic one of the same
    extent. The runs stay apart from the inline spans, so a code listing,
    which may hold no inline span, can still be printed in bold."""
    text: str = ""
    spans: list[LocatedSpan] = field(default_factory=list)
    emphasis: list[LocatedSpan] = field(default_factory=list)

    def content(self) -> Content:
        """The block's content: its text as an ordered list of plain
        strings and spans, each span in place of its characters."""
        # Stable, so a bold run stays before an italic run of the same
        # extent; an emphasis run never shares its extent with an inline
        # span.
        located = sorted(self.spans + self.emphasis,
                         key=lambda ls: (ls.start, -ls.end))
        return self._content(0, len(self.text), located)

    def _content(self, lo: int, hi: int, spans: list[LocatedSpan]) -> Content:
        """The content of text[lo:hi], whose located spans are spans."""
        items: Content = []
        pos, i = lo, 0
        while i < len(spans):
            located = spans[i]
            # The spans after this one that start inside it nest in it.
            j = i + 1
            while j < len(spans) and spans[j].start < located.end:
                j += 1
            if pos < located.start:
                items.append(self.text[pos:located.start])
            items.append(self._span(located, spans[i + 1:j]))
            pos, i = located.end, j
        if pos < hi:
            items.append(self.text[pos:hi])
        return items

    def _span(self, located: LocatedSpan, nested: list[LocatedSpan]) -> Span:
        """The span for one located span: a formula keeps its characters as
        text beside its latex, any other span holds its characters, with
        the nested spans, as a content list."""
        match located.kind:
            case "formula":
                text = self.text[located.start:located.end]
                if not located.latex:
                    raise ValueError(f"inline formula without a LaTeX source: {text!r}")
                return FormulaSpan(text=text, latex=located.latex, bbox=located.bbox)
            case kind:
                return TextSpan(
                    category=kind, bbox=located.bbox,
                    content=self._content(located.start, located.end, nested))


@dataclass
class _Fragment:
    """One line or horizontally separated run of a content item: the slice of
    its text on that line, the baseline Band for line clustering, the XSpan
    horizontal extent for the gap space between items sharing a line, and
    whether a discretionary line-break hyphen follows its last glyph (None
    when the item has no page-stream glyphs). An item that cannot be split —
    XObject content, no glyphs, or a glyph run disagreeing with ci.text —
    stays whole as a single fragment."""
    key: CIKey
    text: str
    band: Band
    xspan: XSpan
    hyphenated: bool | None
    # First glyph's origin x / end x of the last non-whitespace glyph, each
    # only when that glyph advances horizontally; None without glyph
    # geometry (and for rotated text, whose advance is vertical).
    ink_start: float | None = None
    ink_end: float | None = None
    # The glyph painting each non-whitespace character of text, by offset;
    # empty for an item that stays whole. Assembly edits text only by
    # adding or dropping whitespace at its end, which keeps the offsets.
    glyphs: dict[int, GlyphObject] = field(default_factory=dict)


_Item = TypeVar("_Item")


def _cluster_lines(items: list[_Item],
                   band: Callable[[_Item], Band]) -> list[list[_Item]]:
    """Group items into visual lines by baseline proximity, preserving
    the given order within each line. band maps an item to its Band. An
    item joins the current line while the gap between the two ranges
    stays within tolerance. Between same-size runs that is half the
    size: a sub/superscript in the same font sits within it, the next
    line's baseline lies well beyond it. When one side is a distinctly
    smaller font, the tolerance is directional: a raised script/mark
    (e.g. \\textsuperscript) sits up to ~0.7 em above the full-size
    baseline, so the small side may lie 0.9 em above the large side —
    but only 0.35 em below it (a subscript), keeping the next line's
    leading superscript out of the previous line."""
    lines: list[list[_Item]] = []
    cur: list[_Item] = []
    lo = hi = size = 0.0
    for it in items:
        ilo, ihi, isize = band(it)
        big = max(size, isize)
        up_tol = down_tol = 0.5 * big
        if isize < 0.9 * size:    # incoming item is the smaller font
            up_tol, down_tol = 0.9 * big, 0.35 * big
        elif size < 0.9 * isize:  # current line is the smaller font
            up_tol, down_tol = 0.35 * big, 0.9 * big
        if cur and (ilo - hi > down_tol or lo - ihi > up_tol):
            lines.append(cur)
            cur = []
        if not cur:
            lo, hi, size = ilo, ihi, isize
        else:
            lo = min(lo, ilo)
            hi = max(hi, ihi)
            size = max(size, isize)
        cur.append(it)
    if cur:
        lines.append(cur)
    return lines


class TextAssembler:
    """Builds one block's text and inline-span entries from its content
    items. Fragment splitting reads the shared per-page content-stream
    index (PageIndexer); a _LineJoiner joins the fragments into text."""

    def __init__(self, pages: PageIndexer):
        # Shared per-page content-stream indexes (glyphs, hyphens).
        self._pages = pages

    def assemble(
        self, cis: list, spans: list[InlineSpan], page_idx: int,
        label_keys: set[CIKey], link_keys: set[CIKey],
        keep_trailing_hyphen: bool = False, keep_line_breaks: bool = False
    ) -> SpannedText:
        """Build the block's plain text (fragments joined per visual line),
        locate the inline spans (formula / superscript / subscript /
        footnote_mark / footnote_label) overlapping this page in it and
        find its bold and italic runs, returned as one SpannedText. Each
        span's [start, end) character offsets into the text are taken from
        where the span's own CIs landed while the text was built.
        keep_line_breaks joins the lines with newlines and keeps their
        indentation (a code listing) instead of flowing them into one
        line."""
        frags_by_key, fragments = self._split_fragments(cis, label_keys, link_keys)
        self._unify_span_geometry(spans, frags_by_key)
        joined = _LineJoiner(spans, link_keys, keep_line_breaks).join(fragments)
        text = joined.text
        # A non-final split run ending on a hyphenated line keeps the printed
        # hyphen; the word's continuation lives in the next run's block.
        if keep_trailing_hyphen and joined.hyphenated:
            text += "-"
        located = self._locate_spans(spans, page_idx, text, joined.landing_ranges)
        return SpannedText(text, located,
                           _Emphasis(text, joined.glyphs, located).runs())

    def _split_fragments(
        self, cis: list, label_keys: set[CIKey], link_keys: set[CIKey]
    ) -> tuple[dict[CIKey, list[_Fragment]], list[_Fragment]]:
        """Split every content item into line/gap fragments, returned
        both keyed by ci_key and as one flat list in input order; a list
        label gets a trailing space, the separator from its body."""
        frags_by_key: dict[CIKey, list[_Fragment]] = {}
        fragments: list[_Fragment] = []
        for c in cis:
            key = ci_key(c)
            frags = self._fragments(c, split_gaps=key not in link_keys)
            if (key in label_keys and frags[-1].text
                    and not frags[-1].text[-1].isspace()):
                frags[-1].text += " "
            frags_by_key[key] = frags
            fragments.extend(frags)
        return frags_by_key, fragments

    @staticmethod
    def _unify_span_geometry(
        spans: list[InlineSpan],
        frags_by_key: dict[CIKey, list[_Fragment]]) -> None:
        """An inline span renders as one object on its line even where its
        glyph baselines straddle it (a fraction's numerator and
        denominator, a subscript): give all its fragments the span's union
        band so they cluster with the line the span sits on, and the
        span's union extent so a boundary measures from the span's edge,
        not from its last content item in stream order (a trailing
        subscript or a denominator ends left of the span's right edge)."""
        for sp in spans:
            sp_frags = [f for k in ci_keys(sp.elem)
                        for f in frags_by_key.get(k, [])]
            if sp_frags:
                union = Band(min(f.band.lo for f in sp_frags),
                             max(f.band.hi for f in sp_frags),
                             max(f.band.size for f in sp_frags))
                xunion = XSpan(min(f.xspan.x0 for f in sp_frags),
                               max(f.xspan.x1 for f in sp_frags))
                for f in sp_frags:
                    f.band = union
                    f.xspan = xunion

    @staticmethod
    def _locate_spans(spans: list[InlineSpan], page_idx: int, block_text: str,
                      landing_ranges: dict[CIKey, tuple[int, int]]
                      ) -> list[LocatedSpan]:
        """The inline spans located in the block text, in text order, an
        enclosing span first. A span covers the run of its CIs' landing
        ranges, trimmed of whitespace at the edges, so block_text[start:end]
        is the exact span text. A span crossing a visual line break
        includes the joining space. A span that locates no characters (a
        whitespace-only script span, a formula that paints no glyph such as
        a \\qed box) annotates no text and is left out. Two located spans
        are disjoint or nested; a partial overlap raises."""
        located: list[LocatedSpan] = []
        for sp in spans:
            sp_cis = [c for c in content_items(sp.elem)
                      if c.bbox is not None and c.page is not None
                      and c.page.page_idx == page_idx]
            ranges = [landing_ranges[k] for k in map(ci_key, sp_cis)
                      if k in landing_ranges]
            if not ranges:
                continue
            start = min(r[0] for r in ranges)
            end = max(r[1] for r in ranges)
            while start < end and block_text[start].isspace():
                start += 1
            while end > start and block_text[end - 1].isspace():
                end -= 1
            if start < end:
                located.append(LocatedSpan(sp.kind, bbox_around(sp_cis),
                                           start, end, sp.latex))

        # Text order, an enclosing span first; every open span must either
        # have ended or still enclose the current one.
        located.sort(key=lambda ls: (ls.start, -ls.end))
        open_ends: list[int] = []
        for ls in located:
            while open_ends and open_ends[-1] <= ls.start:
                open_ends.pop()
            if open_ends and ls.end > open_ends[-1]:
                raise ValueError(
                    f"inline spans partially overlap in {block_text!r}: "
                    f"{[(ls.kind, ls.start, ls.end) for ls in located]}")
            open_ends.append(ls.end)
        return located

    # ---- fragment splitting ----------------------------------------------

    def _fragments(self, ci: ContentItem, split_gaps: bool = True) -> list[_Fragment]:
        """Split a content item at visual line breaks and, with split_gaps,
        at large horizontal gaps (_split_at_gaps), with each fragment's
        slice of ci.text aligned by _align_line_slices. The item stays whole
        as one fragment when it has no page-stream glyphs or when the glyph
        run and ci.text disagree on non-space content (stacked
        big-delimiter pieces, combining accents in a different order)."""
        assert ci.bbox is not None and ci.page is not None  # _build_blocks collects only such CIs
        key = ci_key(ci)
        text = ci.text or ""
        glyphs: list = []
        hyphen_after: set[int] = set()
        if ci.stream is None:
            index = self._pages.index(ci.page)
            glyphs = index.glyphs_by_mcid.get(ci.mcid, [])
            hyphen_after = index.hyphen_after
        if not glyphs:
            return [_Fragment(key, text, Band(ci.bbox[1], ci.bbox[3], 0.0),
                              XSpan(ci.bbox[0], ci.bbox[2]), None)]

        # Baseline-then-x order, so the clusters come out one visual line each;
        # re-sorting each line by x puts a sub/superscript back in reading
        # position within it.
        lines = _cluster_lines(
            sorted(glyphs, key=lambda g: (round(g.origin[1]), g.bbox[0])),
            lambda g: Band(g.origin[1], g.origin[1], g.size))
        for ln in lines:
            ln.sort(key=lambda g: g.bbox[0])
        # Links and explicit ActualText retain their own whitespace.
        if split_gaps and not any(
                g.mcs is not None and "ActualText" in g.mcs.props for g in glyphs):
            lines = self._split_at_gaps(lines)
        glyph_text = "".join((g.text or "") for ln in lines for g in ln)

        if self._without_whitespace(glyph_text) != self._without_whitespace(text):
            return [_Fragment(key, text, Band.of_glyphs(glyphs),
                              XSpan.of_glyphs(glyphs),
                              id(lines[-1][-1]) in hyphen_after)]

        return [_Fragment(key, piece, Band.of_glyphs(ln), XSpan.of_glyphs(ln),
                          id(ln[-1]) in hyphen_after, *self._ink_extent(ln),
                          glyphs=painted)
                for ln, (piece, painted) in zip(lines, self._align_line_slices(lines, text))]

    @staticmethod
    def _split_at_gaps(lines: list[list]) -> list[list]:
        """Each glyph line split into runs at horizontal gaps wider than
        INTRA_LINE_GAP_EM between two horizontally advancing glyphs, so a
        large gap within a content item is treated exactly like a gap
        between items; inline spans are reunited by _unify_span_geometry
        before assembly."""
        runs: list[list] = []
        for ln in lines:
            start = 0
            for i in range(1, len(ln)):
                prev, cur = ln[i - 1], ln[i]
                gap = cur.origin[0] - prev.origin[0] - prev.displacement[0]
                if (prev.displacement[0] > 0 and cur.displacement[0] > 0
                        and gap > INTRA_LINE_GAP_EM * max(prev.size, cur.size)):
                    runs.append(ln[start:i])
                    start = i
            runs.append(ln[start:])
        return runs

    @staticmethod
    def _without_whitespace(s: str) -> str:
        return "".join(ch for ch in s if not ch.isspace())

    @staticmethod
    def _align_line_slices(lines: list[list[GlyphObject]], text: str
                           ) -> list[tuple[str, dict[int, GlyphObject]]]:
        """Slice text into one piece per visual line by walking it in step
        with each line's glyphs, carrying text's own separator spaces
        along with the char after them, so whitespace at a line boundary
        lands at the head of the following piece; the last piece takes the
        remainder. Each piece comes with the glyph painting each of its
        non-whitespace characters, by offset into the piece."""
        starts: list[int] = []
        painted: list[dict[int, GlyphObject]] = []
        gi = 0
        for ln in lines:
            starts.append(gi)
            painted.append({})
            for g in ln:
                for ch in g.text or "":
                    while gi < len(text) and text[gi] != ch and text[gi].isspace():
                        gi += 1
                    if gi < len(text) and text[gi] == ch:
                        if not ch.isspace():
                            painted[-1][gi - starts[-1]] = g
                        gi += 1
        ends = [*starts[1:], len(text)]
        return [(text[start:end], glyphs)
                for start, end, glyphs in zip(starts, ends, painted)]

    @staticmethod
    def _ink_extent(ln: list) -> tuple[float | None, float | None]:
        """One line's (ink_start, ink_end) fragment fields (see _Fragment):
        first glyph's origin x / end x of the last non-whitespace glyph,
        each only when that glyph advances horizontally."""
        first = ln[0]
        ink_start = first.origin[0] if first.displacement[0] > 0 else None
        ink_end = None
        for g in reversed(ln):
            if not (g.text or "").isspace():
                if g.displacement[0] > 0:
                    ink_end = g.origin[0] + g.displacement[0]
                break
        return ink_start, ink_end


class _JoinedText(NamedTuple):
    """A block's joined text, every content item's [start, end) landing
    range in it, the glyph painting each of its non-whitespace characters
    by offset (where one is known), and whether its last line ends in a
    discretionary line-break hyphen."""
    text: str
    landing_ranges: dict[CIKey, tuple[int, int]]
    glyphs: dict[int, GlyphObject]
    hyphenated: bool


class _LineJoiner:
    """Joins one block's fragments into its text, line by line (join).
    Built per block: holds the block's span and link key sets and the text
    joined so far."""

    # An enumeration marker opening a line: "1)", "a)", "iv)", "(b)". The
    # mandatory closing paren after at most three characters keeps URL, DOI
    # and e-mail continuations from matching — those run long before any ")".
    _ENUM_MARKER = re.compile(r"\(?[0-9a-z]{1,3}\)")

    # Glyphless gap in em between two different inline formulas above which
    # a space separates them (_gap_space): below the thinnest deliberate
    # space (3 mu = 0.167 em) and above italic corrections.
    INTER_FORMULA_GAP_EM = 0.15
    # Ink distance in em below which a recorded trailing space counts as
    # overprinted by a negative kern (_drop_overprinted_spaces).
    OVERPRINT_TOL_EM = 0.05

    def __init__(self, spans: list[InlineSpan], link_keys: set[CIKey],
                 keep_line_breaks: bool):
        # Content items rendered inside an inline formula, keyed to their
        # span: a boundary between two different formulas reads the interword
        # glue, a boundary inside one formula never spaces.
        self._formula_spans = {k: sp for sp in spans
                               if sp.kind == "formula"
                               for k in ci_keys(sp.elem)}
        # Content items of any inline span, exempt from the overprinted-space
        # drop.
        self._span_keys = {k for sp in spans for k in ci_keys(sp.elem)}
        # Content items under Link subtrees, whose unspaced line wraps stay
        # glued.
        self._link_keys = link_keys
        self._keep_line_breaks = keep_line_breaks
        # The text joined so far, with every content item's landing range
        # and the glyphs painting its characters.
        self._text = ""
        self._landing_ranges: dict[CIKey, tuple[int, int]] = {}
        self._glyphs: dict[int, GlyphObject] = {}
        # The junction to the next line: whether the last line ends in a
        # discretionary line-break hyphen, whether whitespace was recorded
        # at its end or on a blank line after it, and its last
        # text-carrying content item.
        self._hyphenated = False
        self._trailing_ws = False
        self._last_key: CIKey | None = None

    def join(self, fragments: list[_Fragment]) -> _JoinedText:
        """Cluster the fragments into visual lines (stream order kept within
        each line) and join them line by line (_append_line). With
        keep_line_breaks every line is one line of a code listing: the
        lines join with a newline and keep their leading whitespace, the
        indentation."""
        for ln in _cluster_lines(fragments, lambda f: f.band):
            self._append_line(ln)
        return _JoinedText(self._text, self._landing_ranges, self._glyphs,
                           self._hyphenated)

    def _append_line(self, ln: list[_Fragment]) -> None:
        """Append one visual line, stripped of its edge whitespace (only
        trailing whitespace with keep_line_breaks), after a newline, the
        joining space (_needs_joining_space) or nothing; a blank line only
        records its whitespace for the next junction."""
        raw, offsets = self._render_line(ln)
        if not raw.strip():
            self._trailing_ws = self._trailing_ws or bool(raw)
            return
        if self._keep_line_breaks:
            line, lead = raw.rstrip(), 0
        else:
            line, lead = raw.strip(), len(raw) - len(raw.lstrip())
        first_key = next((f.key for f in ln if f.text.strip()), None)
        if self._text and self._keep_line_breaks:
            self._text += "\n"
        elif self._text and self._needs_joining_space(raw, line, first_key):
            self._text += " "  # the joining space
        self._note_landing_ranges(ln, offsets, lead, len(line))
        self._note_glyphs(ln, offsets, lead)
        self._text += line
        self._trailing_ws = raw[-1].isspace()
        self._last_key = next(
            (f.key for f in reversed(ln) if f.text.strip()), None)
        self._hyphenated = next(
            (f.hyphenated for f in reversed(ln) if f.hyphenated is not None),
            False)

    def _needs_joining_space(self, raw: str, line: str,
                             first_key: CIKey | None) -> bool:
        """Whether a space joins the text so far and the next line (raw as
        rendered, line stripped). Never after a discretionary line-break
        hyphen: the next line continues the word. Otherwise when whitespace
        was recorded at the junction or the content item changes. Within
        one item the junction stays glued, so a wrapped URL, DOI or
        volume:pages token continues across the break — unless the junction
        is a mid-paragraph hard break whose space TeX swallowed
        (_swallowed_space); inside a Link subtree it stays glued
        regardless."""
        if self._hyphenated:
            return False
        return (self._trailing_ws or raw[0].isspace()
                or first_key != self._last_key
                or (first_key not in self._link_keys
                    and self._swallowed_space(line)))

    def _swallowed_space(self, line: str) -> bool:
        """Whether the junction from the text's end to this line's start
        is a mid-paragraph hard break (\\\\) whose space TeX swallowed:
        both sides alphanumeric, or sentence punctuation before an
        uppercase letter, an enumeration marker, or an opening quote."""
        return ((self._text[-1:].isalnum() and line[0].isalnum())
                or (self._text[-1:] in (".", "!", "?")
                    and (line[0].isupper()
                         or bool(self._ENUM_MARKER.match(line))
                         or line[0] in "“„‘«")))

    def _note_landing_ranges(self, ln: list[_Fragment], offsets: list[int],
                             lead: int, kept_len: int) -> None:
        """Extend each content item's [start, end) landing range by where
        its fragments land when this line is appended to the text; the
        line's rendered text kept raw[lead:lead + kept_len], so whitespace
        stripped at a line edge shrinks the range of the fragment that
        carried it."""
        pos = len(self._text)
        for f, off in zip(ln, offsets):
            start = max(off, lead)
            end = min(off + len(f.text), lead + kept_len)
            if start < end:
                key = f.key
                lo = pos + start - lead
                hi = pos + end - lead
                if key in self._landing_ranges:
                    lo = min(lo, self._landing_ranges[key][0])
                    hi = max(hi, self._landing_ranges[key][1])
                self._landing_ranges[key] = (lo, hi)

    def _note_glyphs(self, ln: list[_Fragment], offsets: list[int], lead: int) -> None:
        """Record the glyph of each of the line's non-whitespace characters
        at the offset where it lands when this line is appended to the
        text; stripping the line's edges drops whitespace only."""
        pos = len(self._text) - lead
        for f, off in zip(ln, offsets):
            for i, g in f.glyphs.items():
                self._glyphs[pos + off + i] = g

    def _render_line(self, ln: list[_Fragment]) -> tuple[str, list[int]]:
        """Concatenate one visual line's fragments into its raw text, with
        each fragment's character offset into it. The only whitespace edits
        are the boundaries no glyph records: a recorded trailing space a
        negative kern overprints is dropped (_drop_overprinted_spaces), and
        a space is inserted into a wide enough glyphless gap
        (_gap_space)."""
        self._drop_overprinted_spaces(ln)
        raw = ""
        offsets: list[int] = []
        prev_f = None
        for f in ln:
            # A zero-width extent is a synthetic ActualText anchor, not
            # glyph geometry: it never separates.
            if (prev_f is not None and f.text
                    and not raw[-1].isspace() and not f.text[0].isspace()
                    and f.xspan.x0 < f.xspan.x1
                    and prev_f.xspan.x0 < prev_f.xspan.x1
                    and self._gap_space(prev_f, f)):
                raw += " "  # the glyphless-gap space
            offsets.append(len(raw))
            raw += f.text
            if f.text.strip():
                prev_f = f
        return raw, offsets

    def _drop_overprinted_spaces(self, ln: list[_Fragment]) -> None:
        """A recorded trailing space whose successor's ink starts at the
        space's own position never rendered (a heading dot pulled back over
        the number's space by a negative kern, a squeezed citation list):
        drop it. Only between different content items outside inline spans,
        and only on horizontally advancing glyph runs — the ink fields are
        None otherwise."""
        for pf, cf in zip(ln, ln[1:]):
            if (pf.text and pf.text[-1].isspace() and cf.text.strip()
                    and cf.key != pf.key
                    and pf.key not in self._span_keys
                    and cf.key not in self._span_keys
                    and pf.ink_end is not None
                    and cf.ink_start is not None):
                em = max(pf.band.size, cf.band.size)
                if em > 0 and (abs(cf.ink_start - pf.ink_end)
                               < self.OVERPRINT_TOL_EM * em):
                    pf.text = pf.text.rstrip()

    def _gap_space(self, prev_f: _Fragment, f: _Fragment) -> bool:
        """Whether a space belongs in the glyphless gap between two adjacent
        fragments on one line. Between two different inline formulas the
        interword glue leaves no glyph, so INTER_FORMULA_GAP_EM decides —
        and a formula entirely left of its predecessor is side-by-side
        content out of x order; a boundary inside one formula never spaces.
        Everywhere else INTRA_LINE_GAP_EM decides (a sectioning number
        before its heading text, side-by-side subfigure labels)."""
        em = max(f.band.size, prev_f.band.size)
        if em <= 0:
            return False
        gap = f.xspan.x0 - prev_f.xspan.x1
        prev_sp = self._formula_spans.get(prev_f.key)
        cur_sp = self._formula_spans.get(f.key)
        if prev_sp is not None and cur_sp is not None:
            return prev_sp is not cur_sp and (
                gap > self.INTER_FORMULA_GAP_EM * em
                or f.xspan.x1 < prev_f.xspan.x0 - em)
        return gap > INTRA_LINE_GAP_EM * em


class _Emphasis:
    """A block's bold and italic runs, read from the fonts of the glyphs
    painting its text. Only letters and digits outside the block's inline
    spans carry a style; whitespace, punctuation, symbols (a bullet set in
    a math font) and the characters of a formula, script or footnote mark
    belong to no run, but a run whose style continues on both sides
    bridges them. So a run starts and ends on a letter or digit and never
    cuts into an inline span. A bold run partially overlapping an italic
    run cuts the italic run at its edge, so bold and italic runs nest
    too."""

    # Bold faces by name, as font descriptors carry no usable weight: a
    # weight word (Bold, also in MinLibBol; Demi, Semibold, Nimbus's Medi),
    # the bold Computer Modern and cm-super families (cmbx, cmb, cmssbx,
    # cmmib, sfbx) and Libertine/Biolinum's B suffix. An italic face
    # declares a nonzero ItalicAngle.
    BOLD_FONT = re.compile(
        r"Bol|Demi|Semibold|-Medi|^(CMB|CMSSBX|CMMIB|SFB|Lin(Libertine|Biolinum)[OT]B)")

    def __init__(self, text: str, glyphs: dict[int, GlyphObject],
                 spans: list[LocatedSpan]):
        in_spans = {i for ls in spans for i in range(ls.start, ls.end)}
        # The characters carrying a style, in text order, with their glyphs.
        self._styled = [(i, g) for i, g in sorted(glyphs.items())
                        if text[i].isalnum() and i not in in_spans]
        self._glyphs = glyphs

    def runs(self) -> list[LocatedSpan]:
        """The bold runs, then the italic runs."""
        bold = self._runs(self._is_bold)
        italic = [piece for run in self._runs(lambda g: g.font.italic_angle != 0)
                  for piece in self._cut(run, bold)]
        return ([self._located("bold", run) for run in bold]
                + [self._located("italic", run) for run in italic])

    @classmethod
    def _is_bold(cls, g: GlyphObject) -> bool:
        # A subset font's name carries a six-letter tag: ABCDEF+CMBX10.
        return cls.BOLD_FONT.search(g.font.fontname.split("+")[-1]) is not None

    def _runs(self, in_style: Callable[[GlyphObject], bool]) -> list[list[int]]:
        """The maximal runs of styled characters in the style, each as its
        characters' offsets."""
        runs: list[list[int]] = [[]]
        for i, g in self._styled:
            if in_style(g):
                runs[-1].append(i)
            elif runs[-1]:
                runs.append([])
        return [run for run in runs if run]

    @staticmethod
    def _cut(run: list[int], bold: list[list[int]]) -> list[list[int]]:
        """An italic run cut at the edges of the bold runs partially
        overlapping it."""
        lo, hi = run[0], run[-1] + 1
        cuts = sorted(edge for b in bold if not (lo <= b[0] and b[-1] < hi)
                      for edge in (b[0], b[-1] + 1) if lo < edge < hi)
        return [list(piece) for _, piece
                in groupby(run, key=lambda i: bisect_right(cuts, i))]

    def _located(self, kind: TextSpanCategory, run: list[int]) -> LocatedSpan:
        """A run as a located span from its first character to its last,
        bounding the glyphs painting them and everything between."""
        start, end = run[0], run[-1] + 1
        return LocatedSpan(kind, bound_box(self._glyphs[i].bbox
                                           for i in range(start, end)
                                           if i in self._glyphs),
                           start, end)
