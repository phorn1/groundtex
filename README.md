# GroundTeX

[Paper](https://arxiv.org/abs/2612.07483) |
[Dataset](https://huggingface.co/datasets/piushorn/groundtex) |
[Benchmark](https://github.com/phorn1/groundtex-bench)

GroundTeX turns the LaTeX sources of arXiv papers into page-level
annotations for document parsing. It compiles each paper into a tagged PDF
and reads the annotation from the PDF's structure tree: every block on
every page, in reading order, with a bounding box, with formulas in LaTeX
and tables in HTML.

Applied to CC-licensed arXiv papers, it yields over 1.2 million annotated
pages. On GroundTeX-Bench, its annotations contain about 7 to 26 times fewer
errors than those of four prior pipelines.

From this source

```latex
\newcommand{\R}{\mathbb{R}}

\section{Method}
We map each input $x \in \R^d$ to a score and report the \emph{accuracy}
in \cref{tab:results}:
\begin{equation}
  s(x) = w^\top x + b \label{eq:score}
\end{equation}
\begin{table}
  \caption{Accuracy per model.}\label{tab:results}
  \begin{tabular}{lc}
    \toprule
    Model & Accuracy \\
    \midrule
    Baseline & 71.3 \\
    Ours & \textbf{84.9} \\
    \bottomrule
  \end{tabular}
\end{table}
```

LaTeX typesets this part of a page, and GroundTeX finds these five blocks
on it, in reading order:

<img src="docs/example.png" alt="The typeset source with one box around each block: section_header, text, formula, caption, table" width="720">

Each block comes with its content:

```json
{ "label": "section_header", "level": "section",
  "bbox": [133.8, 310.3, 211.6, 330.8],
  "content": [{ "label": "bold", "content": ["2 Method"] }] }

{ "label": "text",
  "bbox": [133.8, 337.3, 452.7, 351.4],
  "content": ["We map each input ",
              { "label": "formula", "text": "x∈Rd", "latex": "$x \\in\\mathbb{R} ^d$" },
              " to a score and report the ",
              { "label": "italic", "content": ["accuracy"] },
              " in table 1:"] }

{ "label": "formula",
  "bbox": [271.8, 359.2, 477.5, 373.3],
  "latex": "$$s(x) = w^\\top x + b$$" }

{ "label": "caption",
  "bbox": [240.8, 400.7, 370.4, 414.8],
  "content": ["Table 1: Accuracy per model."] }

{ "label": "table",
  "bbox": [261.6, 415.7, 349.6, 458.8],
  "latex": "\\begin{tabular}{lc} … \\end{tabular}",
  "html": "<table><tr><th>Model</th><th>Accuracy</th></tr><tr><td>Baseline</td><td>71.3</td></tr><tr><td>Ours</td><td>84.9</td></tr></table>" }
```

The blocks hold what the page prints: the section number, the resolved
reference and the caption label are there, the author macro `\R` is
expanded, and the `\label`s are gone. Spans carry bounding boxes too (the
shaded areas in the figure); they are left out here.

A figure or TikZ drawing becomes a `picture` block with a bounding box and
no content.

[docs/format.md](docs/format.md) specifies the format. The comparison with
the other pipelines, GroundTeX-Bench, is in
[groundtex-bench](https://github.com/phorn1/groundtex-bench).

## How it works

1. Download the arXiv e-print and unpack it.
2. Inject `\DocumentMetadata` so LuaLaTeX tags the PDF and attaches the TeX
   source to every formula.
3. Wrap each tabular so its TeX source ships with the table, and each
   `tikzpicture` as a tagged figure.
4. Compile with latexmk and LuaLaTeX. A failed compile gets a control build
   without the wrapping, which tells whether the paper or the pipeline is at
   fault.
5. Walk the PDF structure tree into blocks and order each page by content
   stream position.
6. Expand author macros in every `latex` field and canonicalize formulas.
7. Render each table's tagged cells to HTML, with the header rows and row
   spans its LaTeX declares.

A paper that does not survive tagged compilation is reported as failed,
never extracted approximately.

## Setup

The `Dockerfile` pins the exact toolchain: a fixed TeX Live 2026 snapshot
and an older `luamml`. Build the image and run the pipeline in it:

```sh
docker build -t groundtex .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/out" groundtex \
    groundtex run 2301.00573 --out-root /out --eprint-cache /tmp/eprints
```

Without Docker, the pipeline needs Python 3.11+ with
[uv](https://docs.astral.sh/uv/) and a TeX Live 2026 with LuaLaTeX. The
commands below assume this setup.

## Converting papers

```sh
uv run groundtex run 2301.00573 2301.02623 --jobs 4
```

Each paper gets `out/<id>/` with `groundtex.pdf`, `groundtex.extraction.json`
and `groundtex.report.json`. PDF and extraction exist only for succeeded
runs, the report always: it names the stage and the reason of a failure
([docs/format.md](docs/format.md#run-report)). `--help` lists the options
(output root, e-print cache, compile timeout, bounding boxes).

Most papers are rejected. Of the arXiv papers with LaTeX sources, about 14%
succeed. The usual cause is a LaTeX error under tagging: the paper was
written for an older TeX distribution, does not compile with LuaLaTeX, or
uses a package that does not support tagging yet.

To extract from a tagged PDF that is already compiled:

```sh
uv run groundtex extract --source out/<id>/source --bbox out/<id>/groundtex.pdf
```

## Markdown

```sh
uv run groundtex markdown <arxiv_id> [...]    # or --all
```

Writes one Markdown file per page to `out/<id>/groundtex.markdown/`. Each
block becomes one line, blocks are separated by a blank line. Headings use
`#`, formulas keep their LaTeX in `$…$` and `$$…$$`, tables their HTML;
bold, italic, sub- and superscripts are marked inline.

## Dataset

The dataset is on Hugging Face:
[piushorn/groundtex](https://huggingface.co/datasets/piushorn/groundtex).
It holds 71,158 arXiv papers with 1.2 million annotated pages. Each paper
comes as a tagged PDF with its annotations.

The papers are the ones GroundTeX converts successfully among the arXiv
papers from April 2007 to July 2026 under CC BY, CC BY-SA, CC0 or a
public-domain dedication. `groundtex dataset` builds the dataset from a
pinned snapshot of arXiv. [docs/dataset.md](docs/dataset.md) describes the
build.

## License

The code is under the [MIT License](LICENSE). The papers in the dataset keep
their own licenses, recorded in each paper's metadata.

## Citation

```bibtex
@misc{horn2026groundtex,
    title = {GroundTeX: From Tagged PDF Compilation to Faithful Training Data for Document Parsing},
    author = {Horn, Pius and Keuper, Janis},
    year = {2026},
    eprint = {2612.07483},
    archivePrefix = {arXiv},
    primaryClass = {cs.CV},
    url = {https://arxiv.org/abs/2612.07483}
}
```

## Acknowledgments

This work has been supported by the German Federal Ministry of Research, Technology and Space (BMFTR) in the program "Forschung an Fachhochschulen in Kooperation mit Unternehmen (FH-Kooperativ)" within the joint project **LLMpraxis** under grant 13FH622KX2.

<p align="center">
  <img src="assets/BMFTR_logo.png" alt="BMFTR logo" width="150" />
  <img src="assets/HAW_logo.png" alt="HAW logo" width="150" />
</p>
