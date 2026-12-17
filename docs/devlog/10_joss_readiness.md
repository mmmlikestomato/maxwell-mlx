# Devlog 10 — Local 0.1.1 candidate and JOSS preparation

2026-12-17 · based on 6275699 · Apple M3 · Python 3.13.2 · MLX 0.32.5

## Changes and evidence

- The public v0.1.0 tag points to the packaging failure described in [Devlog 09](09_clean_install.md). The local candidate updates package and citation versions, uses SPDX license metadata and keeps the original tag intact. The release date remains unset until publication. No solver equations changed.
- Built an sdist and a wheel from it. Installed the wheel with the dev extra in a new environment. Verified the dependency declarations, version, package sources, bundled MIT text and `pip check`. The [artifact hashes and measurements](10_data/verification.json) identify this local build. Build inputs came from an exported tree, so the checkout field is null.
- The [verification command](../../tools/verify.py) ran the original 46 tests and the [executable API guide](../api.md). Explicit CPU passed 47/47 in 22.15 s and Metal passed 47/47 in 9.20 s. The CPU job on GitHub [passed for 6275699](https://github.com/mmmlikestomato/maxwell-mlx/actions/runs/49889708645). The revised workflow still needs a run on its own remote commit.
- The four examples ran on the first candidate wheel. The final wheel includes updated license metadata and README text, with identical Python package files. The bend reached 98.64%, the robust splitter reached 87.04% worst-case transmission, and the high-Q JSON matched the archived benchmark. The independent 99-cell check on the final installation gave relative L2 error 6.4475e−6 at 2,459 steps.
- The [weak-mode study](../research.md) reproduced the earlier paired experiment on both builds. The [64 paired records](10_data/weak_mode.json) include rank checks and both references. The improved local derivative did not remove the large physical error in noisy data. These are internal research results.
- Added [reporting instructions](../feedback.md), issue forms, a pull request template, support expectations and a [submission checklist](../joss/README.md). Revised the manuscript to focus on software design, alternatives, research use and limitations. The human review, AI inventory and acknowledgements remain open.

## Offline checks

From the repository root, `python3 tools/check_joss.py` checks versions, required sections, citation keys and local references. Run `python3 tools/check_joss.py --submission` to also fail on unresolved author markers. This check currently fails by design for the unfinished disclosure and acknowledgements. A clean result cannot certify scientific accuracy, authorship, public history or eligibility.

Additional checks used a separate environment with PyYAML, cffconvert and Pandoc. Validate with `cffconvert --validate` at the repository root. From the paper directory run `pandoc paper.md --citeproc --fail-if-warnings -s -o /tmp/maxwell-preview.html`. This is a local citation preview. Inspect the official JOSS rendering separately before submission.
