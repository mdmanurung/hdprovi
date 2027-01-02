# HDProVI Project Handoff

**Updated:** 2027-01-02 03:15 CET  
**Branch / Commit:** `main` @ `3a82349` (synced with `origin/main`)  
**Package / Env:** `hdprovi v4.2.0` (`4.2.1.dev1+g5045b3f59.d20270101` editable in `.venv`)  
**Active Runs / Open `todo/` Tasks:** `0` hdprovi SLURM jobs, `0` background tasks, `0` open `todo/` items (`7/7` `Status: done`).

---

## Completed State (Committed & Pushed in `3a82349`)

- **Manuscript:** `manuscript/draft.md` (*Cell Genomics* Technology article; `18/18` claims `supported` under `validate_ledger.py .lucid-writer/claims.csv --strict`; `0` `[CITATION NEEDED]`, `0` `[EVIDENCE NEEDED]`; two rounds of independent Evidence Auditor + *Cell Genomics* Referee review reconciled).
- **Figures (`manuscript/figures/`):** All 7 Main Figures (`fig1–fig7.{png,pdf}`) and 9 strictly sequential Supplemental Figures (`fig_s1–fig_s9.{png,pdf}`) rendered with *Cell Genomics* uppercase panel labels (`A–F`).
- **Supplemental Tables (`manuscript/tables/`):** Strictly sequential `table_s1` through `table_s9` (+ `table_s2b`), built by `manuscript/build_supplemental_tables.py`.
- **Ledgers & Audit Trail:** `.lucid-writer/{brief.md,claims.csv,decisions.md,evidence.csv,outline.md,review.md}`.
- **Repo Hygiene:** `plans/RFC_V3_MODEL_REDESIGN.md` (superseded historical RFC) and `todo/` remain intentionally untracked/excluded.

---

## Open Tasks

### 1. Required Before *Cell Genomics* Journal Upload (Human-Only)

- [ ] **Fill the 9 `[AUTHOR CHECK]` metadata slots in `manuscript/draft.md`:**
  - `L3`: Co-authors, ORCIDs, institutional affiliations, corresponding email
  - `L5`: Institutional affiliation (`¹`)
  - `L6`: Lead contact email (`*`)
  - `L183`: Resource Availability lead contact email & institutional affiliation
  - `L192`: Archival Zenodo DOI (mint on submission GitHub release)
  - `L199`: Acknowledgments (funding grants, LUMC Shark HPC cluster credits, colleagues)
  - `L203`: Author Contributions (confirm CRediT roles & add co-author initials)
  - `L207`: Declaration of Interests statement
  - `L227`: Key Resources Table HDProVI entry (update commit `5045b3f` -> final submission release tag/commit + Zenodo DOI)
- [ ] **Mint Zenodo archival DOI** on the final GitHub submission release tag (then paste DOI into `manuscript/draft.md` L192 & L227).
- [ ] **Reformat citations & references to *Cell Genomics* style:** Convert inline `(Author, Year)` citations and the alphabetical 33-entry reference list in `manuscript/draft.md` to numbered order-of-appearance format (or import into reference manager / Word / LaTeX submission template).
- [ ] **Prepare the Graphical Abstract** required for *Cell Genomics* Technology submission.

### 2. Optional Follow-Ups (Non-Blocking)

- [ ] *(Optional, ~4 min GPU)* Re-run only the 4 PyTorch scaling arms in `experiments/figures/fig3_hierarchical_latents/run_fig3.py` (which now runs `gc.collect()` between arms) if you want a completely flat `15k–30k` allocator line in `Figure S6A`. Current matched 150-epoch `early_stopping=False` timings (`SLURM 26435825`) in `experiments/figures/output/tables/fig3_scaling.tsv` are already verified and publication-ready.
- [ ] *(Optional, ~30 min GPU)* Submit `experiments/2027-01-01-paper-refresh/run_arm6_longit_drvi_ai.sbatch` if you want a 3rd paired `ambient_isotype` DRVI cohort (`arm6_longit`) beyond the completed `arm3_mule` and `arm4_spa` runs (`n = 2`, 60,000 cells, 71 donors; check SLURM `>10` running-job gate before submitting).
- [ ] *(Optional)* Upgrade secondary conda environments (`datamapplot-venv`, `scvi-test`, `scvi-tune-venv`) from legacy `hdprovi 1.0.0rc3` if still used (primary `.venv` is already on latest editable `4.2.1.dev1`).
- [ ] *(Optional)* Confirm GitHub Actions CI and Read the Docs builds are green on `3a82349`.

---

## Quick Verification Commands (Next Session)

```bash
# Confirm remaining manuscript placeholders
grep -n "AUTHOR CHECK\|CITATION NEEDED\|EVIDENCE NEEDED" manuscript/draft.md

# Re-run strict claim/evidence ledger validation
python3 /home/mdmanurung/.gemini/config/plugins/lucid-writer/skills/lucid-writer/scripts/validate_ledger.py .lucid-writer/claims.csv --strict

# Rebuild sequential supplemental tables if any table inputs change
.venv/bin/python manuscript/build_supplemental_tables.py
```
