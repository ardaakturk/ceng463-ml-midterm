"""Copy the author's own notes from the notebooks into the report, word for word.

Only the formatting changes (Markdown -> LaTeX): headers, bullet lists, bold/code spans and
special characters. The text itself is not edited. Run from the project root:
    .venv/bin/python report/transfer_notes.py
Each note group is written to report/notes/<name>.tex; main.tex includes it with \\maybenote,
which shows the red TODO box while a note does not exist yet.

A note = the Markdown cells that follow a given code cell (until the next code cell),
skipping section headers that start with "# " or "## ".
Notes whose first line contains a routing keyword (e.g. "Failure modes") go to that target
wherever they are in the notebook.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
OUT = ROOT / "report" / "notes"
OUT.mkdir(parents=True, exist_ok=True)

# target name -> (notebook, [code-cell prefixes whose following notes belong to it])
TARGETS = {
    "q1a": ("01_data_preparation", ["# Cell 5", "# Cell 6", "# Cell 7"]),
    "q1b": ("01_data_preparation", ["# Cell 8", "# Cell 9"]),
    "q1c": ("01_data_preparation", ["# Cell 10", "# Cell 11", "# Cell 12"]),
    "q1d": ("01_data_preparation", ["# Cell 13", "# Cell 14"]),
    "q2c": ("02_classification", ["# Cell 9", "# Cell 10", "# Cell 11", "# Cell 12"]),
    "q2d_accuracy": ("02_classification", ["# Cell 13"]),
    "q2d_classweight": ("02_classification", ["# Cell 14"]),
    "q2d_threshold": ("02_classification", ["# Cell 15", "# Cell 16"]),
    "q2d_operating": ("02_classification", ["# Cell 17"]),
    "q2e": ("02_classification", ["# Cell 18", "# Cell 19", "# Cell 20", "# Cell 21"]),
    "q3a": ("03_regression", ["# Cell 2", "# Cell 3", "# Cell 4", "# Cell 5"]),
    "q3b": ("03_regression", ["# Cell 6"]),
    "q3c": ("03_regression", ["# Cell 7"]),
    "q3d": ("03_regression", ["# Cell 8", "# Cell 9"]),
    "q3e": ("03_regression", ["# Cell 10", "# Cell 11"]),
    "q3_test": ("03_regression", ["# Cell 12"]),
    "q4_dt": ("04_trees_ensembles", ["# Cell 3", "# Cell 4"]),
    "q4_paths": ("04_trees_ensembles", ["# Cell 6"]),
    "q4_rf": ("04_trees_ensembles", ["# Cell 9b"]),
    "q4_boost": ("04_trees_ensembles", ["# Cell 13"]),
    "q4_compare": ("04_trees_ensembles", ["# Cell 14", "# Cell 15"]),
    "q5a": ("05_model_selection", ["# Cell 2"]),
    "q5b": ("05_model_selection", ["# Cell 3"]),
    "q5c": ("05_model_selection", ["# Cell 4"]),
    "q5d": ("05_model_selection", ["# Cell 5", "# Cell 6", "# Cell 6b", "# Cell 7", "# Cell 8"]),
    "q5e": ("05_model_selection", ["# Cell 9"]),
}
# A note cell whose first line contains the keyword goes to the target, wherever it is.
ROUTES = {"Failure modes": "q1e"}
# Descriptive cells that introduce the NEXT code cell (not the author's notes): never transferred.
EXCLUDE_FIRST_LINES = {
    "### Audit table", "### Duplicates", "### Targeted checks", "### Stratified vs. random sampling",
    "### Check: the scaler was fitted on train only", "### Check: unseen categories",
    "### Majority-class dummy baseline", "### Logistic Regression", "### Categorical Naive Bayes",
    "### k-Nearest Neighbors",
}
# Sections of notebooks/report_notes.md ("## Title") -> targets.
REPORT_NOTES = {"Introduction": "intro", "Methods": "methods", "Validation scheme": "validation",
                "Limitations": "limitations", "LLM Usage Disclosure": "llm"}


def code_prefix_matches(source, prefix):
    first = source.strip().splitlines()[0] if source.strip() else ""
    # "# Cell 9" must not match "# Cell 9b"; use the separator after the number.
    return re.match(re.escape(prefix) + r"(\s|—|-|$)", first) is not None


def collect(notebook):
    """Map each code-cell first line to the note cells that follow it."""
    cells = json.loads((NB / f"{notebook}.ipynb").read_text())["cells"]
    groups, current, routed = {}, None, {}
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            current = source
            groups.setdefault(current, [])
            continue
        stripped = source.strip()
        if not stripped or stripped.startswith("# ") or stripped.startswith("## "):
            continue
        first = stripped.splitlines()[0]
        if first.strip() in EXCLUDE_FIRST_LINES:
            continue
        target = next((t for k, t in ROUTES.items() if k.lower() in first.lower()), None)
        if target:
            routed.setdefault(target, []).append(stripped)
        elif current is not None:
            groups[current].append(stripped)
    return groups, routed


def inline(text):
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("~", r"\textasciitilde{}"), ("^", r"\^{}"),
                 ("→", r"$\rightarrow$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("×", r"$\times$"),
                 ("−", "--"), ("±", r"$\pm$"), ("≈", r"$\approx$"), ("<=", r"$\leq$"), (">=", r"$\geq$"),
                 (" > ", r" $>$ "), (" < ", r" $<$ ")]:
        text = text.replace(a, b)
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"`([^`]+)`", r"\\texttt{\1}", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", text)
    text = re.sub(r'"([^"]+)"', r"``\1''", text)
    return text


def markdown_to_latex(md):
    out, depth = [], 0
    for raw in md.splitlines():
        line = raw.rstrip()
        if not line.strip():
            while depth:
                out.append("\\end{itemize}")
                depth -= 1
            out.append("")
            continue
        header = re.match(r"^(#{3,6})\s*(.+?):?\s*$", line)
        bullet = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if header:
            while depth:
                out.append("\\end{itemize}")
                depth -= 1
            out.append(f"\\paragraph*{{{inline(header.group(2))}}}")
        elif bullet:
            level = 1 + len(bullet.group(1).replace("\t", "  ")) // 2
            while depth < level:
                out.append("\\begin{itemize}[nosep]")
                depth += 1
            while depth > level:
                out.append("\\end{itemize}")
                depth -= 1
            out.append(f"\\item {inline(bullet.group(2))}")
        else:
            out.append(inline(line.strip()))
    while depth:
        out.append("\\end{itemize}")
        depth -= 1
    return "\n".join(out) + "\n"


def main():
    written = {}
    cache = {}
    for name, (notebook, prefixes) in TARGETS.items():
        if not (NB / f"{notebook}.ipynb").exists():
            continue
        groups, routed = cache.setdefault(notebook, collect(notebook))
        notes = []
        for code_source, note_cells in groups.items():
            if any(code_prefix_matches(code_source, p) for p in prefixes):
                notes.extend(note_cells)
        if notes:
            written[name] = "\n\n".join(notes)
    for notebook in list(cache):
        for target, notes in cache[notebook][1].items():
            written[target] = written.get(target, "") + "\n\n" + "\n\n".join(notes)

    report_notes = NB / "report_notes.md"
    if report_notes.exists():
        for title, body in re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", report_notes.read_text(), re.M | re.S):
            target = REPORT_NOTES.get(title.strip())
            body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
            if target and body.strip():
                written[target] = body.strip()

    for old in OUT.glob("*.tex"):
        old.unlink()
    for name, md in written.items():
        (OUT / f"{name}.tex").write_text(markdown_to_latex(md.strip()))
    print("notes transferred:", ", ".join(sorted(written)) or "none")
    every = set(TARGETS) | set(REPORT_NOTES.values()) | set(ROUTES.values())
    print("still missing:", ", ".join(sorted(every - set(written))))


if __name__ == "__main__":
    main()
