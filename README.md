# Transfer of Gait Region Weights from Bag Carrying to Coat Wearing

Author: Noor Saad. Source release: v1.3.1 (code-only MIT licensing patch). Public implementation, tests, study specifications and aggregate findings.

The classical study tests bag-selected upper/lower GEI score fusion on coat identification with disjoint fitting, validation and test people. The original test is separate from ten overlapping post-test exploratory splits. The cancelled full-body GaitSet branch is excluded.

## Data-free checks

    python verify_release.py
    python -m pytest -q
    python verify_aggregate_results.py

The v1.3.0 suite contains 64 synthetic tests. They validate mathematical/protocol safeguards, not gait recognition accuracy.

## Complete reproduction from the authorized archive

Create a new Python 3.14 environment and install requirements-reproduction.txt. Supply the exact archive yourself, then run:

    python scripts/reproduce_from_archive.py --archive /path/to/casia-b-v1.zip --output /new/path/run-01

The output directory must not exist. The route rebuilds the sequence inventory, roles, all required GEIs, models, selection locks, original test, person-block sensitivity and all ten split fits/tests. It does not need the author's private manifests, images already extracted, trained models or previous scores. It retains integrity checks with newly generated reproduction hash chains. See RAW_REPRODUCTION.md.

The complete route was tested in a newly created virtual environment with freshly installed pinned dependencies on the recorded Windows host. Regenerated GEIs, score arrays and prediction rows matched retained originals; aggregate references also matched. See RAW_REPRODUCTION_REPORT.json. This is retrospective computational reproduction, not independent confirmation on new people or acquisition systems. Other OS/BLAS combinations were not automatically validated.

## Scientific findings

Original LDA CL BG-selected minus equal fusion was -3.19 percentage points. Its percentile interval excluded zero; the post-test person-block sign-flip sensitivity gave p=0.109375. Ten exploratory splits gave five negative and five identical LDA coat contrasts. Lower-only exceeded BG-selected on coats in all ten for both backbones. Overlapping splits are not independent replications.

## Data and licensing

The input is the pinned processed CASIA-B mirror, not verified bit-identical original-provider silhouettes. Dataset access/reuse conditions remain separate. No images, GEIs, fitted models or identity-level predictions are distributed. Keep generated reproduction workspaces private.

The original Python code and synthetic tests are MIT-licensed; see LICENSE and LICENSING.md for the scope. Other material and data are excluded. Archived v1.3.0 DOI: https://doi.org/10.5281/zenodo.25307630 . The previous v1.2.0 archive remains at https://doi.org/10.5281/zenodo.24229763 . The original v1.1.0 archive remains at https://doi.org/10.5281/zenodo.24225532 . Cite the version in CITATION.cff. Software and methodological references are in SOFTWARE.md.

## Ordinal sensitivity supplement

See ORDINAL_ANALYSIS.md and rank_analysis/ for the new post-hoc analysis, all eleven split outcomes and the commands to regenerate them after the raw route. ORCID: https://orcid.org/0009-0008-5726-0942 . The original scientific source is unchanged; ordinal code is a separate addition.

## v1.3.0 diagnostic extension

Rank-5, descriptive split SD and model-payload diagnostics are now included. See REVIEW_DIAGNOSTICS.md for the complete archive-to-diagnostics route and REVIEW_RELEASE_CHECK.json for the actual verification scope. The original v1.2.0 archive remains unchanged. The v1.3.0 source archive is published at https://doi.org/10.5281/zenodo.25307630 and corresponds to Git commit ba8bb524467163c36ecd4ad1275c2035f10c5706.

## Documentation maintenance

The main branch received documentation/metadata corrections on 23 December 2026: the README now consistently identifies v1.3.0, its 64 synthetic tests and its published DOI; CITATION.cff includes that DOI. The accompanying source manifest is updated for these metadata files. No scientific code, settings, aggregate result, release tag or archived ZIP was changed. For the exact archived package and its original manifest, use the v1.3.0 release/DOI rather than the evolving main branch. These corrections are not a new experimental or software release.

Software creators and article authors are different metadata roles. The software citation retains the documented software creator; article coauthorship does not automatically change the authorship of an existing software release. No additional reuse licence or dataset redistribution permission is assigned by this documentation correction.

## v1.3.1 licensing patch

This release adds a code-only MIT grant, its explicit file scope and updated
citation metadata. It makes no changes to scientific Python files, frozen
settings, aggregate references, analysis procedures or results. The software
creator remains Noor Saad; paper authorship is a separate role. The v1.3.0
archive remains the unchanged computational predecessor. No new fitting,
test-set evaluation or independent experiment was performed for this patch.

Release: https://github.com/noorrami/gait-region-weight-transfer/releases/tag/v1.3.1

Version 1.3.1 DOI: https://doi.org/10.5281/zenodo.25582224
