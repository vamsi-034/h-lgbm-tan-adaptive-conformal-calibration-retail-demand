# Changelog — H-LGBM-TAN Revision 2 (`rev2-rerun`)

## Phase 0 — Prepare

- **Branch created:** `rev2-rerun` (branched from `main` with existing v1 submission files preserved cleanly).
- **Backup:** Copied all 13 files in `results/` to `results/v1_submission/` unchanged (`carparts_results.csv`, `combined_results.csv`, `deepar_synthetic_results.csv`, `deepar_uci_results.csv`, `lambda_ablation_carparts_results.csv`, `lambda_ablation_uci_results.csv`, `m5_results.csv`, `mixture_on_lgbm_qr_carparts_runs.csv`, `mixture_on_lgbm_qr_uci_runs.csv`, `results_summary.csv`, `stage1_diagnostics_metrics.csv`, `tft_uci_results.csv`, `uci_results.csv`).
- **Cleanup:** Deleted outdated manuscript copy `TCSST_H-LGBM-TAN_REVISED_FINAL.docx` from the repository root.
- **Gitignore:** Added `code/lightning_logs/` to `.gitignore` and ensured `code/lightning_logs` is excluded from git tracking (`git rm -r --cached --ignore-unmatch code/lightning_logs`).
- **Environment (`results/rev2_environment.txt`):**
  - OS: Windows 10/11 (`Windows-10-10.0.26300-SP0`)
  - Python: `3.11.9`
  - GPU: `NVIDIA GeForce GTX 1650`
  - CUDA (PyTorch build): `12.1` (cuDNN `90100`)
  - PyTorch: `2.5.1+cu121`
  - Key libraries: `lightgbm 4.7.0`, `xgboost 3.2.0`, `numpy 2.4.6`, `pandas 2.3.3`, `scipy 1.17.1`, `scikit-learn 1.9.1`, `psutil 7.2.2`
