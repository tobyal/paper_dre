# Mixwell round 1

Active workspace: `/mnt/sda/ubuntu/lkx/papers/paper_dre` on `ubuntuA6000`.
The Windows directory is only a transfer/review mirror. Downloads use the
workstation proxy through SSH reverse forwarding to `127.0.0.1:17891`.

```bash
cd /mnt/sda/ubuntu/lkx/papers/paper_dre
export http_proxy=http://127.0.0.1:17891 https_proxy=http://127.0.0.1:17891
source .venv/bin/activate
python -m mixwell.env
python -m pytest -q
python -m mixwell.bench generate --config configs/benchmark.yaml
python -m mixwell.bench reference --config configs/benchmark.yaml --workers 8
python -m mixwell.bench run --method baseline --suite smoke --backend cpu
python -m mixwell.bench run --method baseline --suite standard --backend gpu
python -m mixwell.render --method baseline --scene birdwing --res 512 --spp 4
python -m mixwell.bench report --run-id ACTUAL_RUN_ID
```

Do not regenerate frozen input files during research. A clean reproduction
may run the generate command to reproduce arrays from their fixed seed;
compare array content as ZIP timestamps can alter NPZ archive hashes.

Bootstrap on a compatible Linux machine: create a project venv, install
`requirements.lock` (exact direct package versions), clone the upstream URL
from `docs/source_audit.md` into `upstream/mixwell-2026`, and check out SHA
`33d1a1c305628511510e1b7340652b8919c93e34`. A working C++17 compiler and a real
EGL OpenGL 4.3 device are needed. No system packages are installed by the project.
The current venv inherits pre-existing system packages; exact versions and
compiler flags are in `experiments/environment.json`.

The first C++ compile occurs on first CPU call, before timed warmups. GLSL
compilation and buffer transfers are excluded from GPU elapsed queries.
Timing uses 5 warmups/15 repetitions and saves samples; CPU uses one thread.
Rendering reports separate compilation, dispatch and end-to-end costs.
The host is shared; clocks and other workloads are not controlled.

`program.md` is the original task. Start with `docs/replication_report.md` and
`docs/source_audit.md`; raw data live in `experiments/runs/` and
`outputs/baseline/`. Images are reconstructed scenes using original GLSL,
not official screenshots. The reference-defect history is in
`experiments/failures.md`. P5 freeze is indicated only by
`configs/frozen_manifest.json`; candidates must not change frozen files.
