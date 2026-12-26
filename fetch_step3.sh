#!/bin/bash
# Morning fetch for 27B step 3 (job 166419). Run from anywhere:
#   bash ~/Documents/DoesLearningToStopScale/fetch_step3.sh
set -u
BASE=${PERUN_BASE:?set PERUN_BASE to the project folder on the cluster}
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "--- job state:"
ssh perun "sacct -j 166419 --format=JobID,State,ExitCode,Elapsed,End -n | head -4"
scp "perun:$BASE/step3_watch_report.txt" "$HERE/step3_watch_report.txt" 2>/dev/null && { echo "--- watch report:"; cat "$HERE/step3_watch_report.txt"; }
if ssh perun "test -s $BASE/results_27b_step3.tar.gz"; then
  echo "--- fetching results_27b_step3.tar.gz (1-2 GB)..."
  scp "perun:$BASE/results_27b_step3.tar.gz" "$HERE/results_27b_step3.tar.gz" && ls -la "$HERE/results_27b_step3.tar.gz"
else
  echo "--- no results archive yet; tail of the chain log:"
  ssh perun "tail -20 $BASE/repo/train_27b.log"
fi
