# Extraction format

`groundtex.extraction.json` describes every block of a compiled paper, page by
page in reading order.

## Shape

```
{
  source_pdf: str,
  pages: [
    { page_no: int,                       # 1-based
      blocks: [                           # the page's blocks, in reading order
        { label, bbox?,
          content? | text? | latex?, html?,
          level?, cut_before?, cut_after? }
      ] }
  ]
}
```

Reading order is the array order. It is the order LaTeX painted the page,
which puts floats where they appear and front matter where it is printed.

`bbox` is `[x0, y0, x1, y1]` in PDF points, origin top left, y growing
downward, rounded to 0.1 pt. Blocks and spans carry one when the run writes
bounding boxes (the default for `groundtex run` and `groundtex dataset`,
`--bbox` for `groundtex extract`). A bbox bounds the block's tagged
content. Untagged ink can extend past it: extensible delimiters, radical
signs, table rules, TikZ paths and line-break hyphens.

## Blocks

| `label`          | Fields                | Source in the tagged PDF                         |
| ---------------- | --------------------- | ------------------------------------------------ |
| `title`          | `content`             | the document title, page 1 only                  |
| `section_header` | `content`, `level`    | `\section` … `\subparagraph`                     |
| `text`           | `content`             | a paragraph, a list item (marker included), a theorem head, a layout tabular without table source (author blocks) |
| `caption`        | `content`             | a figure, table or other float caption           |
| `footnote`       | `content`             | a footnote body                                  |
| `code`           | `text`                | a verbatim environment                           |
| `formula`        | `latex`               | a display formula                                |
| `table`          | `latex`, `html`       | a tabular                                        |
| `picture`        | —                     | a graphic or a `tikzpicture`                     |

- `picture` has no content field: a figure or TikZ drawing is annotated with
  its `bbox` only.
- `level` is the sectioning command's name: `section`, `subsection`,
  `subsubsection`, `paragraph` or `subparagraph`.
- `title` is the document title only. Templates that do not tag
  `\maketitle` leave it a `text` block; it becomes `title` when its text
  matches the PDF's XMP title, which hyperref sets from `\title`.
- `code` keeps one environment's lines joined with newlines, indentation
  included.
- A caption is a block of its own, placed where it is printed: after its
  figure, before its table. Nothing links it to its float.
- A `footnote` sits where LaTeX painted it: after its column's text, before
  a bottom float. The paragraph that cites it keeps only the mark.
- Citation links and list nesting are not represented; a citation is its
  printed text.

### `latex`

- Author macros (`\newcommand`, `\providecommand`, `\def`,
  `\DeclareMathOperator` from the paper's `.tex` and `.sty` files) are
  expanded. A self-feeding definition leaves its field unexpanded; the run
  report tallies it under `unexpanded_macros`.
- Formulas are one line: `\label`, `\tag`, `\nonumber`, `\notag` removed,
  whitespace collapsed. An inline formula is `$…$`. A display formula is
  `$$…$$` with the environment replaced by its inner form: `equation` → the
  body, `align`/`flalign`/`eqnarray` → `aligned`, `alignat` → `alignedat`,
  `gather`/`multline` → `gathered`.
- A table's `latex` is its tabular environment as written, with author
  `\newcolumntype`s expanded into the column specs.

### `html`

A table's `html` holds its cells as the PDF tags them, so cell text is what
the page prints: citations as numbered, references resolved, macros
typeset. It is a `<table>` of `<tr>` rows with only `colspan`/`rowspan`
attributes. `<th>` marks the rows through the first row with a rule below
it (unless that is the last row), `<td>` the rest. A `\multirow` cell spans
the rows below it (above it, for a negative count) as far as the cells there
are empty. Header and row spans come from the `latex`; when it does not
describe the tagged cells (a different row count, a `\multirow` on an empty
cell), the table has neither. Rows and columns empty in every cell are
dropped. Cell content is text with formulas as `$…$`, `<sub>`/`<sup>` for
scripts and footnote marks, `<img>` for graphics; a nested tabular of one
column (`\makecell`, a stacked header) is its lines joined by `<br>`, any
other nested tabular a nested `<table>`; bold and italic are not marked.

## Inline content

`content` is what the page shows: a list of plain strings and span objects,
each span in place of its characters. Joining the strings and each formula's
`text`, recursively, gives the block's plain text.

```json
"content": ["…primal values ",
            {"label": "formula", "text": "q(λk)<f(xk,yk),", "latex": "$q(\\lambda^k) < f(x^k,y^k),$"},
            {"label": "footnote_mark", "content": ["1"]},
            " i.e., there is a duality gap …"]
```

| Span `label`     | Fields              | Source                                              |
| ---------------- | ------------------- | --------------------------------------------------- |
| `formula`        | `text`, `latex`     | an inline formula; `text` is its printed characters |
| `subscript`      | `content`           | `\textsubscript`                                    |
| `superscript`    | `content`           | `\textsuperscript`                                  |
| `footnote_mark`  | `content`           | a footnote mark in the running text                 |
| `footnote_label` | `content`           | the label opening a `footnote`                      |
| `section_header` | `content`, `level`  | a run-in `\paragraph`/`\subparagraph` head          |
| `bold`           | `content`           | text printed in a bold font                         |
| `italic`         | `content`           | text printed in an italic or slanted font           |

- A `formula` block is a display formula, a `formula` span an inline one.
- Spans other than formulas hold a nested `content` list, so they nest: a
  formula or footnote mark set as a superscript sits inside the
  `superscript` span.
- A formula that prints no text (a `\qed` box, a rule-drawn symbol) yields
  no span.
- Math the document class prints itself (an affiliation or citation mark, a
  footnote symbol) has the class's code as its source, not LaTeX, so it
  yields no `formula` span: it is a `superscript` span when the whole
  formula is one superscript, plain text otherwise.
- `footnote_label` appears only when the document class tags the label;
  otherwise the label is plain text.
- `bold` and `italic` record the fonts the page is printed in, wherever
  they come from (`\emph`, `\textbf`, `{\bf …}`, a class's heading or
  theorem style), so a bold heading is one `bold` span. Only letters and
  digits carry the style: a span starts and ends on one and takes in the
  spaces, punctuation and other spans between them, never part of one.
  Bold italic text is a `bold` span holding an `italic` one.
- A run-in head shares its first line with the paragraph after it and opens
  that paragraph's `content`: a `\paragraph`/`\subparagraph` head as a
  `section_header` span, a theorem head as plain text followed by a space.
  When the paragraph opens with something other than text (a table), the
  head stays a block of its own.

## Cut paragraphs

A paragraph that other content interrupts on the page — a float, a footnote
body, an inline graphic — or that a column break parts becomes one block per
fragment. The fragment before the cut has `cut_after: true`, the one after it
`cut_before: true`, a middle fragment both. The flags are absent otherwise.
Other blocks may sit between the fragments. A split by the paragraph's own
content (a display formula, a subfigure) carries no flags.

A paragraph that continues on the next page becomes two unlinked blocks.

## Run report

`groundtex.report.json` is written for every run, whatever its outcome. Its
`status` is `succeeded`, `aborted` (a guard refused an unsupported input such
as a longtable) or `failed` (no usable tagged PDF). A `failure` names the
`stage`, the `reason` (`FailureReason` in `groundtex/run_report.py`) and, for
compile failures, the `fault`: `paper` when a control build without the
pipeline's wrapping fails too, `pipeline` when it passes.
