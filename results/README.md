# Results directory

Training and evaluation commands write measured JSON, CSV, and PNG files here. Smoke files and detailed error records are ignored by Git. Small full-run metrics, curves, confusion matrices, and comparison plots are allowed by `.gitignore` so they can be reviewed and committed as portfolio evidence.

The [comparison CSV](model_comparison.csv) contains all four full IMDb test evaluations from one Colab Tesla T4 session. The JSON reports record the evaluation settings, hardware, software versions, and metrics. The training curves and confusion matrices are linked from the [project README](../README.md).

The local `*_smoke*` files come from separate execution checks. The `*_validation_errors.json` files contain review text and stay local. Model weights remain in Drive.
