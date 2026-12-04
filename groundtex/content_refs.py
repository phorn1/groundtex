"""Content-item identity, filtering and bounds shared by the walk/build/assembly
trio (struct_walk, block_build, block_text)."""

from collections.abc import Iterable, Iterator
from typing import NamedTuple

from playa.pdftypes import Rect
from playa.structure import ContentItem, Element
from playa.utils import get_bound_rects

from groundtex.schema import BBox


class CIKey(NamedTuple):
    """Identity of a marked-content section. playa creates separate
    ContentItem instances per `.contents` iteration, so sections have no
    stable object identity; role sets and range maps key by this instead."""
    # An MCID alone is unique only within one page's content stream (or one
    # Form XObject's stream): the key carries the page so exclusion sets
    # can span pages when a block does.
    page_idx: int | None
    mcid: int | None
    # The Form XObject stream carrying the section; None for content in the
    # page's own stream. A probe built without it (CIKey(page_idx, mcid))
    # therefore matches page-stream items only.
    stream_objid: int | None = None


def ci_key(ci: ContentItem) -> CIKey:
    """The CIKey identity of one content item."""
    return CIKey(ci.page.page_idx if ci.page is not None else None,
                 ci.mcid,
                 ci.stream.objid if ci.stream is not None else None)


def content_items(elem: Element) -> Iterator[ContentItem]:
    """The ContentItems among the elem subtree's contents."""
    return (ci for ci in elem.contents if isinstance(ci, ContentItem))


def ci_keys(elem: Element) -> Iterator[CIKey]:
    """The CIKeys of the elem subtree's content items."""
    return map(ci_key, content_items(elem))


def bbox_around(cis: Iterable[ContentItem]) -> BBox:
    """The bounding box around content items that all carry a bbox,
    rounded to 0.1 pt."""
    return bound_box(ci.bbox for ci in cis)


def bound_box(rects: Iterable[Rect | None]) -> BBox:
    """The bounding box around rects, rounded to 0.1 pt; a None rect
    bounds nothing."""
    bound = get_bound_rects(rects)
    if bound is None:
        raise ValueError("no box to bound")
    return BBox(*(round(v, 1) for v in bound))