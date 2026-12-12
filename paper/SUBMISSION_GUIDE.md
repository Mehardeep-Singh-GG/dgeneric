# Step-by-Step Submission Guide: *The Journal of Chemical Physics* (*Chemical Physics Software*)

Follow these steps in exact order to verify, archive, and submit `dGENERIC` cleanly to **The Journal of Chemical Physics (JCP)** under its **Chemical Physics Software** section.

---

## Current Project Status & Canonical Links

- **GitHub Repository (Public):** `https://github.com/Mehardeep-Singh-GG/dgeneric`
- **GitHub Actions CI:** `https://github.com/Mehardeep-Singh-GG/dgeneric/actions` (14/14 jobs: `ruff`, `mypy --strict`, 12 parallel `pytest` shards covering all 359 verification tests in strict IEEE-754 `float64`, plus certificate verification)
- **Zenodo Archive (`v0.1.0`):** `https://zenodo.org/records/24672349`
- **Permanent Zenodo DOI:** `https://doi.org/10.5281/zenodo.24672349`
- **Interactive Tutorials:** `https://github.com/Mehardeep-Singh-GG/dgeneric/tree/main/notebooks` (five pre-executed Jupyter notebooks with Colab badges in `notebooks/README.md`)

---

## Verified Co-Author Metadata

| Role | Full Name | Email | Affiliation | ORCID | GitHub |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Corresponding / First Author | Mehardeep Singh | `mehardeep.sim@gmail.com` | Sri Chaitanya Educational Institutions, Chandigarh, India | `0009-0002-0044-0236` (`https://orcid.org/0009-0002-0044-0236`) | `Mehardeep-Singh-GG` |
| Co-Author | Gurarpit Singh | `gurarpit.sml@gmail.com` | Vivekananda Institute of Professional Studies (VIPS), GGSIPU, Delhi, India | *(Add ORCID if registered)* | `gurarpitzz` |

---

## Handoff & Submission Protocol for Co-Author Gurarpit Singh & His AI Agent

If Gurarpit or an AI assistant/agent on his machine is preparing or performing the submission steps, follow this exact checklist.

> **Human-in-the-Loop Rule for Agents:** An AI agent may clone, test, verify SHA-256 certificates, recompile LaTeX, prepare the arXiv source tarball, and stage/verify all form fields, **but MUST pause for explicit human co-author sign-off immediately before clicking final submission on arXiv or JCP Peer X-Press**.

### Phase A: Pre-Submit Co-Author & Zenodo Metadata Alignment (5–10 minutes)

1. **ORCID & CRediT Confirmation (Gurarpit):**
   - If Gurarpit has an ORCID, add `\homepage{https://orcid.org/<YOUR-ORCID>}` right below `\author{Gurarpit Singh}` in [`manuscript.tex`](manuscript.tex) and under his entry in [`../CITATION.cff`](../CITATION.cff), then recompile `manuscript.pdf`.
   - Confirm Gurarpit's CRediT Author Contributions wording in `\subsection*{Author Contributions}` of [`manuscript.tex`](manuscript.tex).
2. **Update Zenodo Creators Metadata (Mehardeep):**
   - Because release `v0.1.0` (`10.5281/zenodo.24672349`) was minted before Gurarpit was added to `CITATION.cff`, Mehardeep should open `https://zenodo.org/records/24672349` → click **Edit** → add **Gurarpit Singh** (`Vivekananda Institute of Professional Studies (VIPS), GGSIPU, Delhi, India`) to **Creators** → **Publish** the metadata update (this keeps DOI `10.5281/zenodo.24672349` identical while syncing author metadata). Optionally tag `v0.1.1` on GitHub if you also want the co-authored TeX/metadata frozen inside a new tarball version.
3. **Read [`manuscript.pdf`](manuscript.pdf) cover-to-cover:**
   - Confirm both authors are comfortable defending every equation, table entry (Tables I–III), figure (Figs. 1–3), scope limitation (Section "Scope Limitations and Maintenance"), and citation if questioned by referees.

### Phase B: Local Integrity & Reproducibility Check (Agent Commands)

Run these commands from a fresh clone on Gurarpit's machine to confirm everything passes bit-identically before uploading anywhere:

```bash
git clone https://github.com/Mehardeep-Singh-GG/dgeneric.git
cd dgeneric

# 1. Install locked Python 3.11+ environment
uv sync --dev

# 2. Verify lint & strict typing (must exit 0)
uv run ruff check src tests benchmarks examples
uv run mypy --strict src

# 3. Verify all 15 SHA-256 benchmark certificates & regenerate LaTeX tables + 3 PDF figures
uv run python benchmarks/reproduce_paper.py --skip-run

# (Optional full rerun from scratch — takes ~5–15 minutes depending on CPU)
# uv run python benchmarks/reproduce_paper.py

# 4. Run full verification suite (359 tests in strict float64)
uv run pytest

# 5. Recompile manuscript & cover letter (optional if tectonic is installed)
cd paper
tectonic manuscript.tex
tectonic cover_letter.tex
```

Also open one Colab link in [`../notebooks/README.md`](../notebooks/README.md) (e.g., Notebook 01) and confirm clean outside installation/execution.

### Phase C: Prepare & Post arXiv Preprint *(Recommended Before or Alongside JCP)*

1. **Assemble a clean staging directory (`arxiv_bundle/`)** — do **NOT** include `cover_letter.*`, `.git`, or Python source code in the arXiv tarball:
   ```bash
   mkdir -p /tmp/dgeneric_arxiv
   cp paper/manuscript.tex paper/references.bib paper/generated_tables.tex /tmp/dgeneric_arxiv/
   cp benchmarks/figures/fig1_conservation_and_baselines.pdf \
      benchmarks/figures/fig2_stochastic_fdt_and_fluctuations.pdf \
      benchmarks/figures/fig3_mori_zwanzig_ood_and_fim.pdf /tmp/dgeneric_arxiv/
   # Rewrite relative figure paths inside /tmp/dgeneric_arxiv/manuscript.tex
   sed -i.bak 's|\.\./benchmarks/figures/||g' /tmp/dgeneric_arxiv/manuscript.tex && rm -f /tmp/dgeneric_arxiv/manuscript.tex.bak
   # Compile once in /tmp/dgeneric_arxiv so references & bibliography resolve cleanly (and keep manuscript.bbl for arXiv if needed)
   cd /tmp/dgeneric_arxiv && tectonic --keep-intermediates manuscript.tex
   tar -czf /tmp/dgeneric_arxiv.tar.gz -C /tmp/dgeneric_arxiv manuscript.tex references.bib generated_tables.tex manuscript.bbl fig1_conservation_and_baselines.pdf fig2_stochastic_fdt_and_fluctuations.pdf fig3_mori_zwanzig_ood_and_fim.pdf
   ```
2. **arXiv Submission Fields:**
   - **Primary category:** `physics.comp-ph` (Computational Physics)
   - **Cross-list:** `physics.chem-ph` (Chemical Physics)
   - **Comments:** `9 pages, 3 figures, 3 tables. Submitted to J. Chem. Phys. (Chemical Physics Software). MIT-licensed JAX library at https://github.com/Mehardeep-Singh-GG/dgeneric ; Zenodo archive (v0.1.0): https://doi.org/10.5281/zenodo.24672349`
   - **Pause for human author approval** before pressing **Submit Article**.

### Phase D: Submit to JCP via Peer X-Press (`https://jcp.peerx-press.org`)

1. **Log in / Link ORCID:**
   - Open `https://jcp.peerx-press.org`.
   - Sign in as corresponding author (**Mehardeep Singh**, `mehardeep.sim@gmail.com`) and verify ORCID `0009-0002-0044-0236` is linked. (Or verify co-author ORCID link for Gurarpit Singh if he submits/links.)
2. **Manuscript Type & Section:**
   - Select **Submit Manuscript** → Article Type: **Article** and Manuscript Section / Special Track: **Chemical Physics Software** (Sherrill *et al.*, *J. Chem. Phys.* **155**, 010401, 2021).
3. **Upload Files:**
   - **Manuscript PDF:** Upload [`manuscript.pdf`](manuscript.pdf) for initial peer review. *(Keep `manuscript.tex`, `generated_tables.tex`, `references.bib`, and `benchmarks/figures/fig1..fig3.pdf` ready for revision/production when AIP requests native LaTeX files.)*
   - **Cover Letter:** Upload [`cover_letter.pdf`](cover_letter.pdf) (or paste plain text from [`cover_letter.md`](cover_letter.md)).
4. **Enter Portal Metadata & Declarations (Copy Exact Strings):**
   - **Title:** `dGENERIC: Differentiable, Thermodynamically Certified Multiphysics and Fluctuating Hydrodynamics in JAX`
   - **Abstract:** Copy the plain-text abstract from `manuscript.tex` lines 42 (replace `$O(1)$` with `O(1)`, `$10\times$` with `10x`, `$<10^{-13}$` with `< 10^-13`, `\texttt{...}` backticks removed if Peer X-Press rejects LaTeX commands).
   - **Co-Authors (Order Matters):**
     1. Mehardeep Singh — `mehardeep.sim@gmail.com` — Sri Chaitanya Educational Institutions, Chandigarh, India — ORCID `0009-0002-0044-0236` (Corresponding Author)
     2. Gurarpit Singh — `gurarpit.sml@gmail.com` — Vivekananda Institute of Professional Studies (VIPS), GGSIPU, Delhi, India
   - **Conflict of Interest:** Confirm **No conflicts of interest** (`The authors have no conflicts to disclose.`).
   - **Data Availability Statement:** Paste verbatim:
     > The complete source code, automated test suite, signed JSON benchmark certificates, pre-executed Jupyter tutorials, and the reproduction script (`benchmarks/reproduce_paper.py`) that programmatically regenerates all quantitative metrics, tables, and figures in this manuscript are openly available under the MIT license at https://github.com/Mehardeep-Singh-GG/dgeneric, and the exact v0.1.0 release evaluated in this article is permanently archived on Zenodo at https://doi.org/10.5281/zenodo.24672349.
   - **Suggested Referees (optional — review before entering):** See [`cover_letter.md`](cover_letter.md) (H. C. Öttinger, A. Donev, A. Mielke, P. J. Morrison, S. S. Schoenholz) after confirming no recent co-authorship or COI.
5. **Inspect Merged Proof PDF & Human Approval:**
   - Peer X-Press builds a combined cover-sheet + manuscript PDF. Inspect every page (author block, equations, Tables I–III, Figs. 1–3, references).
   - **Require human sign-off** before clicking **Approve Submission**, then record the assigned manuscript ID (e.g., `JCP26-AR-XXXXX`).

---

## What to Expect During JCP Review

- **Technical check (2–5 days):** Editorial staff verify Data Availability, Conflict of Interest, Author Contributions, figure readability, and open-source repository access + permanent Zenodo DOI.
- **Editorial assignment & triage (~1–2 weeks):** An Associate Editor evaluates fit for *Chemical Physics Software* (novel capability + chemical physics relevance + open-source documentation/tests per Sherrill *et al.* 2021).
- **Peer review (~4–8 weeks):** Referees routinely test installing the repository (`uv sync --dev` or `pip install`), run a notebook/script, audit honest scope limitations, and check baseline comparisons. Having 359 passing tests, 14/14 green CI shards, 5 executed notebooks, `LIMITATIONS.md`, and `benchmarks/reproduce_paper.py` addresses these checks directly.
