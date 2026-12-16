# v1.3.0: post-hoc Rank-5 and resource-payload reproduction

This version extends v1.2.0 without changing its primary computational source, weights, endpoints or results. It adds the diagnostics previously delivered only with the manuscript: all 36 original-split aggregate Rank-5 cells, four descriptive sample SDs over ten overlapping splits, and stored-array payloads. These remain post-hoc, not an independent experiment or new tuned model. No biometric images, GEIs, fitted models or individual predictions are distributed. The original no-additional-reuse-license statement remains applicable.

## Complete route from an authorized archive

Use the pinned scientific dependencies in requirements-reproduction.txt. The archive must match the processed CASIA-B mirror and SHA256 documented in REPRODUCIBILITY.md; it is not verified bit-identical to the official silhouettes.

```text
python verify_release.py
python -m pytest -q -p no:cacheprovider
python scripts/reproduce_from_archive.py --archive /authorized/casia-b-v1.zip --output /new/study_workspace
python scripts/run_review_diagnostics.py --project-root /new/study_workspace --output /new/review_output
python scripts/verify_review_diagnostics.py --report /new/review_output/review_diagnostics.json
```

For an already reproduced workspace, run the last two commands only. Source and workspace paths may differ: invoke the diagnostic scripts from this release and pass the workspace using --project-root. The output directory must be new. No fitting or parameter selection occurs in the diagnostic script. The verifier compares aggregate values to review_analysis/aggregate_reference.json. Sources and plans are hashed in the generated report.

The original raw/ordinal routes remain documented separately. RAW_REPRODUCTION_REPORT.json describes earlier original-route verification; it must not be interpreted as a newly executed cold v1.3.0 experiment. REVIEW_RELEASE_CHECK.json records the actual scope of this release check, including replay on previously cold-rebuilt inputs. Peak process RAM and original hardware telemetry were not recorded; payload bytes are not peak RAM.
