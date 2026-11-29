#!/usr/bin/env bash
# Copy the optimisation log and the report PDF from ~/reports into reports/, then commit everything
# that changed in the repository.
# Usage: tools/commit-snapshot.sh "message"
set -euo pipefail
cd /srv/dsv4/run
cp -p "$HOME/reports/DSV4 optimisation log.md" reports/
cp -p "$HOME/reports/report/report.pdf" reports/
git add -A
git diff --cached --quiet && { echo "nothing changed"; exit 0; }
git commit -q -m "${1:?commit message}"
git log --oneline -1
