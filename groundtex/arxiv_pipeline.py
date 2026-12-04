"""Download arXiv sources, compile with tagpdf, and extract ground truth.

Usage: uv run groundtex run arxiv_id [arxiv_id ...] [options]

Each run writes groundtex.report.json with its outcome, except --prep-only,
which produces only the rewritten sources.
"""

import argparse
import gzip
import json
import logging
import os
import re
import shutil
import tarfile
import time
import urllib.request
import zlib
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from groundtex.extract_ground_truth import (
    ExtractionError,
    FormulaPageSplitError,
    SourceMappingError,
    TableGridError,
    TableSourceMissingError,
    TableTextOutsideCellsError,
    extract_document,
)
from groundtex.latex_compile import compile_lualatex
from groundtex.run_report import (
    CompileFailed,
    CompileFailure,
    Crashed,
    FailureReason,
    Fault,
    Output,
    PipelineAbort,
    RunReport,
    Stage,
    Succeeded,
)
from groundtex.tex_macros import strip_comments
from groundtex.tex_rewrite import (
    LongtableUnsupportedError,
    NoDocumentclassError,
    RewriteError,
    SourceParseError,
    TableEnvUnsupportedError,
    WrapperUnsupportedError,
    apply_source_wraps,
    patch_documentmetadata,
)

log = logging.getLogger("arxiv_pipeline")

OUT_ROOT = Path("out")
EPRINT_CACHE = Path(".cache") / "eprints"
REPORT_FILE = "groundtex.report.json"
PDF_FILE = "groundtex.pdf"
EXTRACTION_FILE = "groundtex.extraction.json"
COMPILE_TIMEOUT = 120


@dataclass(frozen=True)
class PaperDir:
    """One paper's output directory: the deliverables, the run report and
    the build directories."""
    root: Path

    @property
    def source(self) -> Path:
        """Unpacked, rewritten TeX tree; the main build runs in it."""
        return self.root / "source"

    @property
    def control(self) -> Path:
        """Build of a compile failure's control compile."""
        return self.root / "control"

    @property
    def pdf(self) -> Path:
        return self.root / PDF_FILE

    @property
    def extraction(self) -> Path:
        return self.root / EXTRACTION_FILE

    @property
    def report(self) -> Path:
        return self.root / REPORT_FILE

    def clear_outputs(self, *, keep_pdf: bool = False) -> None:
        """Remove the deliverables."""
        stale = [self.extraction]
        if not keep_pdf:
            stale.append(self.pdf)
        for path in stale:
            path.unlink(missing_ok=True)

    def remove_build_dirs(self) -> None:
        for build_dir in (self.source, self.control):
            if build_dir.exists():
                shutil.rmtree(build_dir)


def tarball_path(eprint_cache: Path, arxiv_id: str) -> Path:
    return eprint_cache / f"{arxiv_id}.tar.gz"


@contextmanager
def replace_when_written(path: Path) -> Iterator[Path]:
    """A .part file beside path to write into: it replaces path once the
    block completes and is removed when the block raises, so path never
    holds a partial write."""
    part = path.with_name(path.name + ".part")
    try:
        yield part
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def write_json(path: Path, data: dict) -> None:
    """Replace a JSON file after writing it in full."""
    with replace_when_written(path) as part:
        part.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def record_failure(arxiv_id: str, out_dir: Path, stage: Stage | None,
                   reason: FailureReason, detail: str,
                   elapsed_seconds: float | None = None) -> RunReport:
    """Write the report of a paper that failed outside run()."""
    report = RunReport(arxiv_id, stage=stage, elapsed_seconds=elapsed_seconds,
                       outcome=Crashed(reason, detail))
    paper = PaperDir(out_dir)
    paper.root.mkdir(parents=True, exist_ok=True)
    write_json(paper.report, report.as_dict())
    paper.clear_outputs()
    return report


# ─────────── Pipeline stages ───────────

def fetch_eprint(arxiv_id: str, eprint_cache: Path, *, offline: bool = False) -> Path:
    """Return the cached e-print, downloading it if needed."""
    tarball = tarball_path(eprint_cache, arxiv_id)
    if tarball.exists():
        return tarball

    if offline:
        raise FileNotFoundError(f"source archive missing: {tarball}")
    tarball.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://arxiv.org/e-print/{arxiv_id}"
    log.info("Downloading %s", url)
    # Interrupted downloads must not become cache hits.
    with (replace_when_written(tarball) as part,
          urllib.request.urlopen(url, timeout=60) as response,
          part.open("wb") as file):
        shutil.copyfileobj(response, file)
    return tarball


def unpack_eprint(eprint: Path, dest: Path) -> None:
    """Unpack a tar archive or a single gzipped source; reject PDF-only papers."""
    log.info("Unpacking %s → %s", eprint.name, dest)
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(eprint) as tf:
            tf.extractall(dest, filter="data")
    except tarfile.ReadError:
        pass
    else:
        return

    content = eprint.read_bytes()
    if not content.startswith(b"%PDF-"):
        try:
            content = gzip.decompress(content)
        except (gzip.BadGzipFile, EOFError, zlib.error):
            # Evict corrupt downloads so the next run fetches them again.
            eprint.unlink()
            raise
    if content.startswith(b"%PDF-"):
        raise PipelineAbort(
            FailureReason.PDF_ONLY_SOURCE,
            "e-print is a PDF, not a source archive (PDF-only submission)")
    (dest / "main.tex").write_bytes(content)


def find_main_tex(build_dir: Path) -> Path:
    """The toplevel .tex: the one 00README.json declares, else the one
    top-level .tex with an uncommented \\documentclass and \\begin{document};
    among several candidates, a sole main.tex."""
    candidates: list[Path] = []
    readme = build_dir / "00README.json"
    if readme.exists():
        meta = json.loads(readme.read_text())
        candidates = [build_dir / src["filename"] for src in meta.get("sources", [])
                      if src.get("usage") == "toplevel"]
    if not candidates:
        for tex in sorted(build_dir.glob("*.tex")):
            text = strip_comments(tex.read_text(encoding="utf-8", errors="surrogateescape"))
            if (re.search(r"^\s*\\documentclass", text, re.MULTILINE)
                    and r"\begin{document}" in text):
                candidates.append(tex)

    root = build_dir.resolve()
    for tex in candidates:
        if not tex.resolve().is_relative_to(root):
            raise PipelineAbort(
                FailureReason.NO_TOPLEVEL_TEX,
                f"toplevel .tex outside source directory: {tex}")
        if not tex.is_file():
            raise PipelineAbort(
                FailureReason.NO_TOPLEVEL_TEX,
                f"toplevel .tex is not a file: {tex}")

    if not candidates:
        raise PipelineAbort(
            FailureReason.NO_TOPLEVEL_TEX,
            f"no toplevel .tex in {build_dir}")
    if len(candidates) == 1:
        return candidates[0]
    # Prefer main.tex over supplements and templates.
    mains = [tex for tex in candidates if tex.name.lower() == "main.tex"]
    if len(mains) == 1:
        return mains[0]
    raise PipelineAbort(
        FailureReason.NO_TOPLEVEL_TEX,
        f"ambiguous toplevel .tex in {build_dir}: "
        + ", ".join(os.path.relpath(tex, build_dir) for tex in candidates))


def rewrite_tex(tex: Path, rewrite: Callable[[str], str]) -> None:
    """Rewrite a source file and translate refusals into report reasons."""
    reasons = {
        LongtableUnsupportedError: FailureReason.LONGTABLE_UNSUPPORTED,
        TableEnvUnsupportedError: FailureReason.TABLE_ENV_UNSUPPORTED,
        WrapperUnsupportedError: FailureReason.WRAPPER_UNSUPPORTED,
        SourceParseError: FailureReason.SOURCE_PARSE_FAILURE,
        NoDocumentclassError: FailureReason.NO_DOCUMENTCLASS,
    }
    # TeX ends a line at CR, LF or CRLF alike; LF keeps \r out of latex fields.
    body = (tex.read_bytes().decode("utf-8", errors="surrogateescape")
            .replace("\r\n", "\n").replace("\r", "\n"))
    try:
        patched = rewrite(body)
    except RewriteError as e:
        raise PipelineAbort(reasons[type(e)], str(e), file=str(tex),
                            offset=e.offset, snippet=e.snippet) from e
    tex.write_bytes(patched.encode("utf-8", errors="surrogateescape"))


def patch_all_sources(build_dir: Path) -> None:
    for tex in sorted(build_dir.rglob("*.tex")):
        rewrite_tex(tex, apply_source_wraps)


def prepare_build(tarball: Path, build_dir: Path) -> Path:
    """Unpack sources and inject tagging metadata into the main TeX file."""
    if build_dir.exists():
        shutil.rmtree(build_dir)
    unpack_eprint(tarball, build_dir)
    main_tex = find_main_tex(build_dir)
    rewrite_tex(main_tex, patch_documentmetadata)
    log.info("Patched %s", main_tex)
    return main_tex


def classify_fault(tarball: Path, ctrl_dir: Path, timeout: int) -> Fault:
    """Compile with tagging metadata but no table or TikZ wraps.

    A control passing every gate attributes the failure to our wraps;
    a failed gate attributes it to the paper. Exceptions leave it unknown.
    """
    try:
        main_tex = prepare_build(tarball, ctrl_dir)
        compile_lualatex(main_tex, ctrl_dir, timeout)
    except CompileFailure:
        return Fault.PAPER
    except Exception as e:
        log.warning("Control compile could not classify fault: %r", e)
        return Fault.UNKNOWN
    return Fault.PIPELINE


def build(report: RunReport, paper: PaperDir, tarball: Path,
          compile_timeout: int) -> None:
    """Prepare and compile downloaded sources into the paper's PDF, tracking
    the stage on the report."""
    report.stage = Stage.PREPARE
    if paper.control.exists():
        shutil.rmtree(paper.control)
    main_tex = prepare_build(tarball, paper.source)
    report.main_tex = os.path.relpath(main_tex, paper.source)

    report.stage = Stage.PATCH_SOURCES
    patch_all_sources(paper.source)

    report.stage = Stage.COMPILE
    try:
        compiled_pdf = compile_lualatex(main_tex, paper.source, compile_timeout)
    except CompileFailure as e:
        if e.reason != FailureReason.COMPILE_TIMEOUT:
            e.fault = classify_fault(tarball, paper.control, compile_timeout)
        raise
    # This filename becomes source_pdf in the extraction.
    shutil.copy2(compiled_pdf, paper.pdf)


def extract_deliverable(paper: PaperDir, include_bboxes: bool = True) -> Output:
    """Run the extraction stage on the paper's PDF, write its JSON and
    return counts."""
    reasons = {
        SourceMappingError: FailureReason.SOURCE_MAPPING_COLLISION,
        FormulaPageSplitError: FailureReason.FORMULA_PAGE_SPLIT,
        TableTextOutsideCellsError: FailureReason.TABLE_TEXT_OUTSIDE_CELLS,
        TableGridError: FailureReason.TABLE_GRID_IRREGULAR,
        TableSourceMissingError: FailureReason.TABLE_SOURCE_MISSING,
    }
    log.info("Extracting ground truth from %s", paper.pdf)
    try:
        doc, unexpanded = extract_document(paper.pdf, paper.source)
    except ExtractionError as e:
        raise PipelineAbort(reasons[type(e)], str(e), snippet=e.snippet) from e

    label_counts: Counter[str] = Counter(block.category for block in doc.blocks())
    output = Output(
        n_blocks=sum(label_counts.values()),
        n_pages=len(doc.pages),
        label_counts=dict(label_counts),
        unexpanded_macros=dict(unexpanded))
    write_json(paper.extraction, doc.to_json(include_bboxes))
    return output


# ─────────── Orchestration ───────────

def run(arxiv_id: str, paper: PaperDir, tarball: Path | None,
        compile_timeout: int, include_bboxes: bool = True,
        remove_build_files: bool = False) -> RunReport:
    """Process one paper; tarball=None (--extract-only) skips the build and
    reuses the paper's existing PDF and sources."""
    started = time.monotonic()
    extract_only = tarball is None
    report = RunReport(arxiv_id, stage=Stage.EXTRACT_GT if extract_only else Stage.PREPARE)

    try:
        paper.root.mkdir(parents=True, exist_ok=True)
        paper.report.unlink(missing_ok=True)
        paper.clear_outputs(keep_pdf=extract_only)
        if tarball is None:
            report.main_tex = os.path.relpath(find_main_tex(paper.source), paper.source)
        else:
            build(report, paper, tarball, compile_timeout)

        report.stage = Stage.EXTRACT_GT
        report.outcome = Succeeded(extract_deliverable(paper, include_bboxes))

    except PipelineAbort as e:
        report.outcome = e.outcome
        log.error("Aborted at %s (%s): %s",
                  report.stage, e.outcome.reason, e.outcome.detail)

    except CompileFailure as e:
        report.outcome = CompileFailed(e.reason, e.fault, e.detail)
        log.error("Failed (%s, fault=%s): %s; see %s",
                  e.reason, e.fault, e.detail, e.log_path)

    except Exception as e:
        report.outcome = Crashed(FailureReason.UNEXPECTED, repr(e))
        # Record the failure so other papers in the batch can continue.
        log.exception("Unexpected failure in stage %s", report.stage)

    finally:
        report.elapsed_seconds = round(time.monotonic() - started, 3)
        try:
            write_json(paper.report, report.as_dict())
        except Exception as e:
            report.outcome = Crashed(FailureReason.UNEXPECTED, repr(e))
            log.exception("%s: could not write run report", arxiv_id)
        if not isinstance(report.outcome, Succeeded):
            try:
                paper.clear_outputs(keep_pdf=extract_only)
            except OSError:
                log.exception("%s: could not remove failed run outputs", arxiv_id)

    if tarball is not None and remove_build_files:
        try:
            paper.remove_build_dirs()
        except OSError as e:
            log.warning("%s: cleanup failed; keeping the run result: %r", paper.root, e)
    return report


def prep(paper: PaperDir, tarball: Path) -> bool:
    """Prepare source/ for regression comparisons without compiling or reporting."""
    try:
        prepare_build(tarball, paper.source)
        patch_all_sources(paper.source)
    except Exception as e:
        log.error("%s: prep failed: %r", paper.root.name, e)
        return False
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="groundtex run",
        description="Extract ground truth from arXiv sources using tagged LuaLaTeX.")
    parser.add_argument("arxiv_ids", nargs="+", metavar="arxiv_id",
                        help="paper IDs; multiple papers run as a parallel batch")
    parser.add_argument("--offline", action="store_true",
                        help="use cached sources only; never download")
    parser.add_argument("--bbox", action=argparse.BooleanOptionalAction, default=True,
                        help="emit bounding boxes on blocks and spans (default: enabled)")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT,
                        help="root for the per-paper output directories, one "
                             "<out-root>/<id>/ each (default: out)")
    parser.add_argument("--eprint-cache", type=Path, default=EPRINT_CACHE,
                        help="shared e-print tarball cache, one <id>.tar.gz per "
                             "paper (default: .cache/eprints)")
    parser.add_argument("--compile-timeout", type=int, default=COMPILE_TIMEOUT,
                        help="seconds before a latexmk run (main or control) is "
                             f"killed (default: {COMPILE_TIMEOUT})")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                        help="parallel paper runs in a batch (default: CPU count)")
    exclusive = parser.add_mutually_exclusive_group()
    exclusive.add_argument("--prep-only", action="store_true",
                           help="stop after the source rewrites; only <out>/source/ "
                                "is written (for source-level A/Bs)")
    exclusive.add_argument("--extract-only", action="store_true",
                           help="redo only the extraction on each paper's existing "
                                "groundtex.pdf and source/ (for extraction-level A/Bs)")
    exclusive.add_argument("--remove-build-files", action="store_true",
                           help="after each run, remove source/ and control/")
    args = parser.parse_args(argv)

    if args.extract_only:
        # Check all inputs before any run replaces existing results.
        for arxiv_id in args.arxiv_ids:
            paper = PaperDir(args.out_root / arxiv_id)
            if not (paper.pdf.is_file() and paper.source.is_dir()):
                parser.error(f"--extract-only needs an existing {PDF_FILE} and "
                             f"source/ under {paper.root}")

    return args


def run_batch(args: argparse.Namespace) -> int:
    """Run every paper in the batch and print a summary; return the exit code."""
    def paper(arxiv_id: str) -> PaperDir:
        return PaperDir(args.out_root / arxiv_id)

    def map_papers(fn: Callable, calls: list[tuple]) -> list:
        """Apply fn to each argument tuple; a single call runs in-process."""
        if len(calls) <= 1:
            return [fn(*call) for call in calls]
        # Suppress interleaved per-stage INFO logs from workers.
        quiet = partial(logging.basicConfig, level=logging.WARNING, force=True,
                        format="%(levelname)s: %(message)s")
        with ProcessPoolExecutor(min(args.jobs, len(calls)), initializer=quiet) as pool:
            return [future.result() for future in [pool.submit(fn, *call) for call in calls]]

    if args.extract_only:
        return summarize_reports(map_papers(run, [
            (arxiv_id, paper(arxiv_id), None, args.compile_timeout, args.bbox)
            for arxiv_id in args.arxiv_ids]))

    # Downloads run serially (arXiv rate-limits parallel bursts); workers
    # receive cached paths and never download.
    tarballs: dict[str, Path] = {}
    download_failures: list[RunReport] = []
    for arxiv_id in args.arxiv_ids:
        try:
            tarballs[arxiv_id] = fetch_eprint(arxiv_id, args.eprint_cache, offline=args.offline)
        except Exception as e:
            log.error("Download of %s failed: %r", arxiv_id, e)
            if not args.prep_only:
                download_failures.append(record_failure(
                    arxiv_id, paper(arxiv_id).root, Stage.DOWNLOAD,
                    FailureReason.DOWNLOAD_FAILED, repr(e)))

    if args.prep_only:
        n_ok = sum(map_papers(prep, [(paper(arxiv_id), tarball)
                                     for arxiv_id, tarball in tarballs.items()]))
        print(f"{n_ok}/{len(args.arxiv_ids)} prepared")
        return 0 if n_ok == len(args.arxiv_ids) else 1

    return summarize_reports(download_failures + map_papers(run, [
        (arxiv_id, paper(arxiv_id), tarball, args.compile_timeout, args.bbox,
         args.remove_build_files)
        for arxiv_id, tarball in tarballs.items()]))


def summarize_reports(reports: list[RunReport]) -> int:
    n_ok = 0
    for report in reports:
        arxiv_id = report.arxiv_id
        outcome = report.outcome
        if isinstance(outcome, Succeeded):
            n_ok += 1
            print(f"{arxiv_id}: succeeded — {outcome.output.n_blocks} blocks "
                  f"across {outcome.output.n_pages} pages")
        elif isinstance(outcome, CompileFailed):
            print(f"{arxiv_id}: failed ({outcome.reason}, fault={outcome.fault})")
        else:
            print(f"{arxiv_id}: {outcome.status} ({outcome.reason})")
    print(f"{n_ok}/{len(reports)} succeeded")
    return 0 if n_ok == len(reports) else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    return run_batch(args)
