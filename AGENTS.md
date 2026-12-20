# Repository Guidelines

## Project Structure

This Portuguese-language tutorial teaches binary logistic regression through Seu Bento’s café example. Start with `00_README.md` for the chapter map. Chapters 01–05 cover theory, `06_da_teoria_ao_codigo.md` connects formulas to both implementations, and `09_glossario.md` defines key terms. The R and Python scripts live at the repository root alongside the chapters. The version 1 PDF and `old/` contain earlier material.

## Setup and Local Execution

Run commands from the repository root. The Markdown chapters need no build step.

- `Rscript 07_implementacao_r.R` runs the R analysis and installs missing packages from CRAN.
- For Python, create a virtual environment, install dependencies, and run the analysis.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy scikit-learn statsmodels matplotlib
python 08_implementacao_python.py
```

Both scripts reuse `dados.csv`. If it is absent, the first script generates 350 observations with columns `y`, `x1`, and `x2`. Keep local data, generated plots, and virtual environments out of commits.

## Coding Style and Naming

Write chapters, comments, and console messages in Portuguese using UTF-8. Preserve two-digit filename prefixes and update the chapter map when renaming files. Use two spaces and `<-` for R assignments, and four spaces for Python indentation. Use `snake_case` for functions such as `carregar_dados` and uppercase names such as `SEMENTE` for configuration. Match existing formatting. No formatter or linter is configured.

## Testing Guidelines

The project has no automated test suite or coverage threshold. For changes affecting both implementations, run both scripts against the same CSV.

- Check that row counts and class totals agree. Training splits can differ, so compare coefficient signs and odds ratio interpretations across runs.
- Open each generated `*_eda.png` and `*_roc.png` to check labels and readability.
- Update chapter 6 when output changes. Preview edited Markdown to verify equations and relative links.

## Commits and Pull Requests

Local Git history is unavailable. Use short, imperative commit subjects such as `Corrige cálculo dos efeitos marginais`. In pull requests, describe the change, link related issues, and list the commands you ran. Include sample output or plots when results change.
