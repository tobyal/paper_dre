# Frozen reproduction inputs

`round1-inputs.tar.gz` is the original server-created archive, copied without alteration.
Verify with `sha256sum -c SHA256SUMS` from this directory, then extract it from the repository root.
It contains data/cases, data/reference, data/scenes, data/lut, the baseline geometry inputs,
stress inputs/reference caches, and the original upstream GLSL.
The original scientific snapshot is `round1-results-v1`; the publication snapshot is `github-round1-v1`.
The authoritative file freeze is `configs/frozen_manifest.json`.
Upstream Mixwell source: https://github.com/dougjam/mixwell-2026,
commit `33d1a1c305628511510e1b7340652b8919c93e34`, MIT license preserved in the repository LICENSE.
Paper PDFs, Python environments, compiled libraries and large rendered fields are not included.
