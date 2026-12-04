"""Compile tagged LaTeX and return a PDF suitable for ground-truth extraction.

Reject compile errors, missing heading tags, disconnected content, headings
nested under paragraphs, pages inserted from PDF files and text outside the
tagging. The main and control builds use the same checks.
"""

import logging
import os
import re
import signal
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import playa
from playa.content import TextObject, XObjectObject
from playa.structure import Element, Tree

from groundtex.run_report import CompileFailure, FailureReason
from groundtex.struct_walk import StructWalker
from groundtex.tex_macros import strip_comments

log = logging.getLogger("latex_compile")


def compile_lualatex(main_tex: Path, build_dir: Path, timeout: int) -> Path:
    """Compile beside main_tex and return the PDF once it passes every check.

    build_dir is the source root whose sectioning commands the heading check
    counts. Raises CompileFailure for a timeout, a LaTeX error, a missing PDF
    or a failed tag-structure check.
    """
    log_path = main_tex.with_suffix(".log")
    deadline = time.monotonic() + timeout
    returncode = _run_latexmk(main_tex, timeout, log_path)

    def latex_error() -> str | None:
        return (_first_latex_error(log_path.read_text(errors="replace"))
                if log_path.exists() else None)

    # latexmk also stops at bibtex/biber errors (e.g. duplicate entries),
    # before the passes that resolve citations. It records the stopped rules
    # as up to date, so the rerun forces them (-g) past those errors (-f).
    if returncode != 0 and log_path.exists() and latex_error() is None:
        _run_latexmk(main_tex, max(1, int(deadline - time.monotonic())),
                     log_path, force=True)

    pdf = main_tex.with_suffix(".pdf")
    error = latex_error()
    if not pdf.exists() or error is not None:
        raise CompileFailure(FailureReason.COMPILE_ERROR, error, log_path)

    with playa.open(pdf) as doc:
        if (detail := _untagged_headings(doc, build_dir, main_tex)) is not None:
            raise CompileFailure(FailureReason.HEADINGS_UNTAGGED, detail, log_path)
        if (detail := _disconnected_content(doc)) is not None:
            raise CompileFailure(FailureReason.STRUCT_TREE_DISCONNECTED, detail, log_path)
        if (detail := _headings_nested_in_text(doc)) is not None:
            raise CompileFailure(FailureReason.HEADINGS_NESTED_IN_TEXT, detail, log_path)
        if (detail := _inserted_pdf_pages(doc)) is not None:
            raise CompileFailure(FailureReason.PDF_PAGES_INSERTED, detail, log_path)
        if (detail := _untagged_text(doc)) is not None:
            raise CompileFailure(FailureReason.TEXT_UNTAGGED, detail, log_path)
    return pdf


def _run_latexmk(main_tex: Path, timeout: int, log_path: Path, *,
                 force: bool = False) -> int:
    """Run latexmk beside main_tex and return its exit code. On timeout, kill
    the whole process group so latexmk's children do not keep running, and
    raise CompileFailure."""
    cmd = [
        "latexmk",
        "-lualatex",
        "-interaction=nonstopmode",
        "-shell-escape",
        "-halt-on-error",
        *(["-f", "-g"] if force else []),
        main_tex.name,
    ]
    log.info("Running latexmk")
    # Keep error headlines and tagpdf counters on one line for log parsing.
    env = {**os.environ, "max_print_line": "10000"}
    proc = subprocess.Popen(cmd, cwd=main_tex.parent, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, env=env,
                            start_new_session=True)
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        log.warning("latexmk exceeded %ds, killing process group", timeout)
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        raise CompileFailure(
            FailureReason.COMPILE_TIMEOUT,
            f"latexmk killed after {timeout}s", log_path) from None
    if returncode != 0:
        log.warning("latexmk returned %d (cwd=%s)", returncode, main_tex.parent)
    return returncode


def _first_latex_error(log_text: str) -> str | None:
    """The first LaTeX error in the log, including package continuation lines.

    Raises RuntimeError for a tagpdf para-hook imbalance without an error:
    tagging went inactive before the document ended.
    """
    lines = log_text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("! "):
            # Package errors may continue on lines prefixed with (package).
            msg = line[2:].strip()
            for nxt in lines[i+1:]:
                m = re.match(r"\([\w-]+\)\s*(.*)", nxt)
                if not m:
                    break
                msg = f"{msg} {m.group(1).strip()}"
            return msg
    if re.search(r"automatic begin \(\d+\) and end \(\d+\)", log_text):
        raise RuntimeError("tagpdf para-hook imbalance without a LaTeX error "
                           "— tagging went inactive before end-document")
    return None


# ─────────── Tag-structure checks ───────────
# Each returns the failure detail when the PDF fails the check, else None.

def _untagged_headings(doc: playa.Document, build_dir: Path,
                       main_tex: Path) -> str | None:
    """The source has sectioning commands, but the PDF no heading tag."""
    if doc.structure is not None and doc.structure.find(
            lambda el: el.type in StructWalker.HEADING_TAGS) is not None:
        return None
    # tagpdf's heading tags have the same names as LaTeX sectioning commands.
    command = re.compile(r"\\(?:" + "|".join(StructWalker.HEADING_TAGS) + r")\b")
    n_commands = sum(
        len(command.findall(strip_comments(
            tex.read_text(encoding="utf-8", errors="surrogateescape"))))
        for tex in sorted(build_dir.rglob("*.tex")))
    if n_commands == 0:
        return None
    body = main_tex.read_text(encoding="utf-8", errors="surrogateescape")
    cls = re.search(r"\\documentclass\s*(?:\[.*?\])?\s*\{([^}]+)\}",
                    strip_comments(body), re.S)
    return (f"none of the {n_commands} sectioning commands (\\section, "
            "\\subsection, …) in the source produced a tagged heading "
            "in the PDF; every section heading would be a plain text block"
            + (f" (documentclass {cls.group(1)})" if cls else ""))


def _disconnected_content(doc: playa.Document) -> str | None:
    """Content-owning struct elements are unreachable from the structure
    tree root. Owners under Artifact are exempt: artifacts intentionally sit
    outside the tagged content."""
    if doc.structure is None:
        return None
    reachable: set[Element] = set()
    stack = [el for el in doc.structure if isinstance(el, Element)]
    while stack:
        el = stack.pop()
        # Avoid revisiting shared children or cycles in malformed /K graphs.
        if el in reachable:
            continue
        reachable.add(el)
        stack.extend(kid for kid in el if isinstance(kid, Element))
    owners: set[Element] = set()
    for page in doc.pages:
        owners.update(el for el in page.structure if el is not None)
    disconnected = sum(
        1 for owner in owners
        if not any(el in reachable or el.type == "Artifact" for el in _lineage(owner)))
    if disconnected == 0:
        return None
    return (f"{disconnected} of {len(owners)} content-owning struct elements "
            "are unreachable from the structure tree root; their marked "
            "content is invisible to extraction")


def _headings_nested_in_text(doc: playa.Document) -> str | None:
    """Headings sit in a Sect with a text/P ancestor. tcolorbox subtitles also
    use Sect, so only a Sect holding an actual heading tag counts."""
    if doc.structure is None:
        return None
    nested = 0
    for heading in doc.structure.find_all(
            lambda el: el.type in StructWalker.HEADING_TAGS):
        above = [el.type for el in _lineage(heading)][1:]
        if "Sect" in above and any(
                tag in {"text", "P"} for tag in above[above.index("Sect") + 1:]):
            nested += 1
    if nested == 0:
        return None
    return (f"{nested} heading elements have a Sect container nested under a "
            "paragraph (text/P); extraction would absorb their headings into "
            "the enclosing text block")


def _inserted_pdf_pages(doc: playa.Document) -> str | None:
    """Pages inserted from a PDF file by pdfpages (\\includepdf): the first
    page of each insertion is a Figure with the default alt text "File
    <name>", the later pages are imported PDF pages marked as Artifact.
    Artifact imports count when they cover at least 15% of a page; class
    logos stay below that."""
    artifact_pages = 0
    for page in doc.pages:
        area = 0.0
        for obj in page:
            if (isinstance(obj, XObjectObject)
                    and "PTEX.PageNumber" in obj.stream.attrs
                    and any(m.tag == "Artifact" for m in obj.mcstack)):
                x0, y0, x1, y1 = obj.bbox
                area += (max(0.0, min(x1, page.width) - max(x0, 0.0))
                         * max(0.0, min(y1, page.height) - max(y0, 0.0)))
        if area >= 0.15 * page.width * page.height:
            artifact_pages += 1
    figures = 0 if doc.structure is None else sum(
        1 for _ in doc.structure.find_all(
            lambda el: el.type == "Figure"
            and (el.alternate_description or "").startswith("File ")))
    if artifact_pages == 0 and figures == 0:
        return None
    return (f"\\includepdf inserted PDF pages: {figures} tagged as a figure "
            f"with alt text \"File <name>\", {artifact_pages} marked as "
            "artifact; extraction sees their text as one picture or not at all")


def _untagged_text(doc: playa.Document) -> str | None:
    """A page has at least 50 letters or digits outside any marked content:
    text that tagging missed (tagunmarked=false leaves it unmarked). Only
    letters and digits count, so line-break hyphens and dot leaders do not."""
    pages = []
    for number, page in enumerate(doc.pages, start=1):
        count = 0
        for obj in page:
            if not isinstance(obj, TextObject):
                continue
            for g in obj:
                if not g.mcstack and g.text:
                    count += sum(c.isalnum() for c in g.text)
        if count >= 50:
            pages.append((number, count))
    if not pages:
        return None
    worst = max(pages, key=lambda p: p[1])
    return (f"untagged letters or digits on {len(pages)} of {len(doc.pages)} "
            f"pages reach 50 (most: {worst[1]} on page {worst[0]}); "
            "extraction would lose that text")


def _lineage(el: Element) -> Iterator[Element]:
    """el, then its ancestors up to the structure root; a parent cycle in a
    malformed /P chain ends the walk at its first repeat."""
    seen: set[Element] = set()
    node: Element | Tree | None = el
    while isinstance(node, Element) and node not in seen:
        seen.add(node)
        yield node
        node = node.parent
