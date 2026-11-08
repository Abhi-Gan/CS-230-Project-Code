#!/usr/bin/env bash
# Runs the POC: download a small dataset from S3, train, upload results back
# to S3. Deliberately small/fast (sklearn's diabetes dataset, staged in S3 by
# generate_upload_dataset.py) -- the point is proving the S3 + training + checkpoint +
# upload mechanics work end to end, not real data or model quality. Real
# training will need its own download step for the actual (large) ACS
# dataset once that's ready.
#
# Upload always runs, even if training fails, so a failed run's error.txt
# still makes it to S3 before anything happens to the instance -- important
# if you're chaining a stop/terminate onto this (see below), since that
# destroys the local disk, including the only other copy of the traceback.
#
# Safe to run locally or on EC2 -- doesn't touch the instance itself on its
# own. On EC2, chain a shutdown onto this if you want the instance to stop
# (default launch setting) or terminate (if you set "Shutdown behavior:
# Terminate" at launch) itself when done, success or failure:
#   src/poc/run_poc.sh ; sudo shutdown -h now
set -uo pipefail  # no -e: we need to reach the upload step even if training fails

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"$HERE/download_poc_data.sh" || exit 1  # nothing to train or upload if this fails

python3 "$HERE/train.py"
train_status=$?

"$HERE/upload_results.sh"  # always attempt this, so results/errors reach S3 either way

exit "$train_status"
