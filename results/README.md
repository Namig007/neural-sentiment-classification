# Results directory

Training and evaluation commands write measured JSON, CSV, and PNG files here. Smoke files and detailed error records are ignored by Git. Small full-run metrics, curves, confusion matrices, and comparison plots are allowed by `.gitignore` so they can be reviewed and committed as portfolio evidence.

No full-dataset experiment has been run in the current environment. The comparison uses compatible full-test records. Current smoke evaluations write `*_smoke_validation.json`. Any local `*_smoke_test*` files came from the earlier workflow and are excluded from the comparison.
