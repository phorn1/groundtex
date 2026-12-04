"""Convert a paper's groundtex.extraction.json into one Markdown file per page.

Writes <out-root>/<id>/groundtex.markdown/<page_no:03d>.mmd, replacing an
existing folder. The input format is documented in docs/format.md.
Anything the extraction does not promise raises: the paper is reported on
stderr, the batch continues, and the exit code is 1.

Usage:
    uv run groundtex markdown <arxiv_id> [<arxiv_id> ...] [--out-root DIR]
    uv run groundtex markdown --all [--out-root DIR]
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

# The pipeline's per-paper output root, resolved against the working
# directory; run from the repo root.
OUT_ROOT = Path("out")


def escape_prose(s: str) -> str:
    return s.replace("*", "\\*").replace("_", "\\_").replace("$", "\\$")


def render_content(content: list, emphasis: bool = True) -> str:
    """Inline content: plain strings escaped, each span rendered in place;
    without emphasis, bold and italic spans render as their content."""
    parts = []
    for i, item in enumerate(content):
        if isinstance(item, str):
            parts.append(escape_prose(item))
            continue
        inner = render_content(item.get("content", []), emphasis)
        match item["label"]:
            case "formula":
                parts.append(item["latex"])
            case "bold":
                parts.append(f"**{inner}**" if emphasis else inner)
            case "italic":
                parts.append(f"*{inner}*" if emphasis else inner)
            case "section_header":
                parts.append(inner)
            case "superscript" | "footnote_mark":
                parts.append(f"<sup>{inner}</sup>")
            case "subscript":
                parts.append(f"<sub>{inner}</sub>")
            case "footnote_label":
                # The footnote body's label is set flush against its text;
                # give it a separating space unless the text has one.
                following = content[i + 1] if i + 1 < len(content) else ""
                space = "" if isinstance(following, str) and following.startswith(" ") else " "
                parts.append(f"<sup>{inner}</sup>{space}")
            case other:
                raise ValueError(f"unknown span label {other!r}")
    return "".join(parts)


def render_heading(block: dict) -> str:
    """A sectioning heading as a Markdown heading, which carries no
    emphasis of its own; a run-in head as its text, in its own style."""
    heading = render_content(block["content"], emphasis=False)
    match block["level"]:
        case "section":
            return "## " + heading
        case "subsection":
            return "### " + heading
        case "subsubsection":
            return "#### " + heading
        case "paragraph" | "subparagraph":
            return render_content(block["content"])
        case other:
            raise ValueError(f"unknown heading level {other!r}")


def render_block(block: dict, opens_line: bool) -> str:
    """The block's Markdown; opens_line is false for a cut continuation,
    which is appended to its fragment's line."""
    match block["label"]:
        case "title":
            return "# " + render_content(block["content"], emphasis=False)
        case "section_header":
            return render_heading(block)
        case "text" | "caption" | "footnote":
            paragraph = render_content(block["content"])
            # A line opening with a heading or quote marker would be read as one.
            if opens_line and paragraph.startswith(("#", ">")):
                return "\\" + paragraph
            return paragraph
        case "formula":
            return block["latex"]
        case "table":
            return block["html"]
        case "picture":
            return "![](image)"
        case "code":
            return "```\n" + block["text"] + "\n```"
        case other:
            raise ValueError(f"unknown block label {other!r}")


def join_cut(fragment: str, continuation: str) -> str:
    """A fragment ending in a hyphen was broken at a line end: drop the
    hyphen and glue; otherwise the parts join with one space."""
    if fragment.endswith("-"):
        return fragment[:-1] + continuation
    return fragment + " " + continuation


def render_page(blocks: list[dict]) -> str:
    """The page's Markdown: one paragraph per block, a cut block's
    continuation appended to the fragment's paragraph."""
    paragraphs: list[str] = []
    open_fragment: int | None = None    # index of the paragraph awaiting a continuation

    for block in blocks:
        cut_before = block.get("cut_before", False)
        cut_after = block.get("cut_after", False)
        if block["label"] == "code" and (cut_before or cut_after):
            raise ValueError(f"cut flag on a code block: {block['text']!r}")
        rendered = render_block(block, opens_line=not cut_before)

        if cut_before:
            if open_fragment is None:
                raise ValueError(f"cut_before with no open fragment: {rendered!r}")
            paragraphs[open_fragment] = join_cut(paragraphs[open_fragment], rendered)
            # A middle piece carries both flags and keeps the fragment open.
            if not cut_after:
                open_fragment = None
        else:
            paragraphs.append(rendered)
            if cut_after:
                if open_fragment is not None:
                    raise ValueError(f"cut_after while a fragment is open: {rendered!r}")
                open_fragment = len(paragraphs) - 1

    if open_fragment is not None:
        raise ValueError(f"cut_after without continuation: {paragraphs[open_fragment]!r}")
    return "\n\n".join(paragraphs) + "\n" if paragraphs else ""


def convert_paper(paper_dir: Path) -> None:
    extraction = json.loads((paper_dir / "groundtex.extraction.json").read_text())
    pages = [(page["page_no"], render_page(page["blocks"]))
             for page in extraction["pages"]]
    md_dir = paper_dir / "groundtex.markdown"
    if md_dir.exists():
        shutil.rmtree(md_dir)
    md_dir.mkdir()
    for page_no, markdown in pages:
        (md_dir / f"{page_no:03d}.mmd").write_text(markdown)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="groundtex markdown", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arxiv_ids", nargs="*", help="arxiv ids")
    parser.add_argument("--all", action="store_true",
                        help="convert every <out-root> paper with a "
                             "groundtex.extraction.json")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT,
                        help="per-paper output root (default: out; pass "
                             "groundtex-bench's out/papers for the benchmark "
                             "set)")
    args = parser.parse_args(argv)

    if args.all:
        paper_dirs = sorted(p.parent
                            for p in args.out_root.glob("*/groundtex.extraction.json"))
    else:
        paper_dirs = [args.out_root / arxiv_id for arxiv_id in args.arxiv_ids]
    if not paper_dirs:
        sys.exit("nothing to convert: pass arxiv ids or --all")

    failed = 0
    for paper_dir in paper_dirs:
        try:
            convert_paper(paper_dir)
        except Exception as exc:
            failed += 1
            print(f"{paper_dir.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
    if len(paper_dirs) > 1:
        print(f"converted {len(paper_dirs) - failed}/{len(paper_dirs)} papers")
    if failed:
        sys.exit(1)
