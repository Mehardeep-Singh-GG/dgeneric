# Step-by-Step Submission Guide: *The Journal of Chemical Physics* (*Chemical Physics Software*)

Follow these steps in exact order to submit `dGENERIC` cleanly to **The Journal of Chemical Physics (JCP)** under its **Chemical Physics Software** section.

---

## Step 1: Quick Pre-Submission Checks (10 minutes)

1. **Add your corresponding email address**
   - In [`manuscript.tex`](manuscript.tex), uncomment and fill in `\email{your-email@domain.com}` right below `\homepage{https://orcid.org/0009-0002-0044-0236}`.
   - Do the same in [`cover_letter.tex`](cover_letter.tex) (and optionally [`pyproject.toml`](../pyproject.toml) / [`CITATION.cff`](../CITATION.cff)), then recompile both PDFs:
     ```bash
     cd paper
     tectonic manuscript.tex
     tectonic cover_letter.tex
     ```
2. **Verify GitHub Actions CI & one Colab notebook**
   - Open `https://github.com/Mehardeep-Singh-GG/dgeneric/actions` and confirm the latest CI run (`ruff`, `mypy --strict`, `pytest`) is green.
   - Click one **Open in Colab** badge in [`../notebooks/README.md`](../notebooks/README.md) (for example, Notebook 01) and run all cells once to verify outside users can install and run `dGENERIC` cleanly.
3. **Read [`manuscript.pdf`](manuscript.pdf) cover-to-cover**
   - Confirm you are comfortable defending every equation, table entry, benchmark limitation, and reference if a referee questions it.

---

## Step 2: Archive Release `v0.1.0` & Mint a Permanent Zenodo DOI (10 minutes)

JCP *Chemical Physics Software* expects an immutable, citable snapshot of the exact code described in the paper (not just a moving `main` branch).

1. Go to [https://zenodo.org](https://zenodo.org) and sign in with your **GitHub** account.
2. Open **GitHub** settings inside Zenodo (`Account -> GitHub`) and toggle **ON** the repository `Mehardeep-Singh-GG/dgeneric`.
3. On GitHub (`https://github.com/Mehardeep-Singh-GG/dgeneric/releases/new`):
   - **Tag version:** `v0.1.0`
   - **Target:** `main`
   - **Release title:** `dGENERIC v0.1.0`
   - Click **Publish release**.
4. Wait ~1 minute and refresh Zenodo to copy the minted **Concept/Version DOI** (e.g., `10.5281/zenodo.XXXXXXX`).
5. Paste that DOI into:
   - [`manuscript.tex`](manuscript.tex) in the `Data Availability` section (replacing the `% Archival Zenodo DOI...` comment), and recompile `manuscript.pdf`.
   - [`../CITATION.cff`](../CITATION.cff) (`doi: "10.5281/zenodo.XXXXXXX"`) and [`../README.md`](../README.md) (optional Zenodo badge).

---

## Step 3: Post Preprint on arXiv *(Recommended before or alongside JCP)*

1. In `paper/`, ensure your manuscript compiles as standalone TeX + `.bbl` + figures (or upload `manuscript.tex`, `references.bib`, `generated_tables.tex`, `cover_letter.tex` exclusion—do **not** upload `cover_letter.*` to arXiv—and `../benchmarks/figures/fig1..fig3.pdf`).
   - Note: arXiv prefers figures in the same directory or relative subfolder inside the submission tarball, so if uploading source files to arXiv, copy `fig1_conservation_and_baselines.pdf`, `fig2_stochastic_fdt_and_fluctuations.pdf`, and `fig3_mori_zwanzig_ood_and_fim.pdf` beside `manuscript.tex` and adjust the `\includegraphics` paths accordingly in a temporary export folder.
2. Choose primary category **`physics.comp-ph`** (Computational Physics) and cross-list **`physics.chem-ph`** (Chemical Physics).
3. Put the GitHub link (`https://github.com/Mehardeep-Singh-GG/dgeneric`) and Zenodo DOI in the arXiv **Comments** field.

---

## Step 4: Submit via JCP Peer X-Press (`https://jcp.peerx-press.org`)

1. **Log in / Register & Link ORCID**
   - Go to [https://jcp.peerx-press.org](https://jcp.peerx-press.org).
   - Sign in (or register if new) and link your **ORCID** (`0009-0002-0044-0236`) inside your profile.
2. **Start New Submission**
   - Select **Submit Manuscript** → choose Article Type: **Article** (or **Chemical Physics Software** if listed separately as a subtype/special section; if JCP asks for Manuscript Category/Section during metadata entry, explicitly select **Chemical Physics Software**).
3. **Upload Files**
   - For initial peer review, upload your compiled **`manuscript.pdf`** (already includes figures, tables, and references cleanly in REVTeX 4.2 two-column format).
   - *(Keep `manuscript.tex`, `generated_tables.tex`, `references.bib`, and the three `.pdf` figures ready for the revision/production stage, when AIP requests native LaTeX source files.)*
   - For the **Cover Letter**, either upload `cover_letter.pdf` or paste the clean text from [`cover_letter.md`](cover_letter.md).
4. **Enter Metadata & Declarations**
   - **Title & Abstract:** copy verbatim from `manuscript.tex` (avoid raw TeX macros in plain-text boxes if the portal asks for ASCII/Unicode abstract text).
   - **Funding / Acknowledgments & COI:** confirm **no conflicts of interest** (matching the `Author Declarations` section in the manuscript).
   - **Data Availability Statement:** match the manuscript statement pointing to `https://github.com/Mehardeep-Singh-GG/dgeneric` and your Zenodo DOI.
   - **Suggested Reviewers:** optionally enter 3–5 domain experts from [`cover_letter.md`](cover_letter.md) after confirming you have no recent co-authorship or personal conflict with them.
5. **Approve the System-Merged Proof PDF**
   - Peer X-Press will merge your cover page + manuscript PDF and ask you to review & approve it. Inspect every page (equations, Table I–III, Figs. 1–3, references) and click **Approve Submission**.
   - Record your assigned manuscript ID (e.g., `JCP26-AR-XXXXX`).

---

## Step 5: What to Expect During Review

- **Technical check (2–5 days):** Editorial staff verify Data Availability, Conflict of Interest, Author Contributions, figure readability, and open-source code access.
- **Editorial assignment & triage (~1–2 weeks):** An Associate Editor checks fit for *Chemical Physics Software* (novel capability + chemical physics relevance + open-source documentation/tests per Sherrill et al. 2021).
- **Peer review (~4–8 weeks):** Referees commonly test installing your repo (`pip install "git+..."` or `uv sync --dev`), run an example/notebook, check limitations honestly stated, and inspect comparisons against standard baselines. Because `dGENERIC` already has 359 passing tests, 5 executed notebooks, `LIMITATIONS.md`, and `benchmarks/reproduce_paper.py`, you are in a strong position to handle referee verification requests cleanly.
