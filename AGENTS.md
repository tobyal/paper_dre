# Remote research workspace

The user authorized `program.md` on ubuntuA6000 at
`/mnt/sda/ubuntu/lkx/papers/paper_dre`. This Windows directory is a transfer
staging area; run experiments on the remote server, not on the workstation.
Downloads must use the workstation proxy forwarded to remote 127.0.0.1:17891.
Reuse the existing tunnel; auxiliary SSH/SCP calls use ClearAllForwardings=yes.
Never modify the parent repository or unrelated workloads on this shared server.
Use only a project virtual environment; no system installation.
The user explicitly authorized publication from this server to
https://github.com/tobyal/paper_dre on 2026-12-04.
Keep official upstream source unchanged, with its SHA and license recorded.
Do not perform candidate optimization before the P5 replication gate is met.
Record failures, unresolved references and incomplete requirements explicitly.
After P5, freeze baseline, reference, benchmark, tests, scenes and acceptance
thresholds. Fixes require a new manifest and reevaluation of affected results.
