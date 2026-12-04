"""Payload format of the table-source /AF stream, shared by the arxiv
pipeline (encoder) and the ground-truth extractor (decoder).

The pipeline wraps each table float's tabular-bearing span in a
\\tagstructbegin{tag=NonStruct, texsource=...} element; tagpdf ships the
texsource value as an /AF Source stream on that element. The payload is the
comma-joined base64 of each inner tabular's LaTeX source, in document order.
Raw TeX inside \\detokenize would be mangled (% comments, whitespace, active
chars); base64 is catcode-12 and comma-free, so each source and the list
separator round-trip byte-exact.
"""

import base64

# Structure tag of the injected wrapper element.
SOURCE_WRAPPER_TAG = "NonStruct"


def encode_sources(sources: list[str]) -> str:
    """Comma-joined base64 of the given sources, preserving order."""
    return ",".join(
        base64.b64encode(s.encode("utf-8")).decode("ascii") for s in sources)


def decode_sources(payload: str) -> list[str]:
    """Inverse of encode_sources; an empty payload decodes to no entries."""
    return [base64.b64decode(p).decode("utf-8") for p in payload.split(",") if p]