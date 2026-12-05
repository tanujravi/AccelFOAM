#!/bin/bash
# Pause the corpus driver at a case boundary: wait DELAY s, then stop right
# after the next "campaign ... rc=" line (a finished campaign), or after
# GRACE s more regardless (campaigns resume; at most one batch is lost).
# Also stops the queued pass-2 unit and removes run dirs a stop leaves in /tmp.
cd "$(dirname "$0")"
DELAY=${DELAY:-3600}; GRACE=${GRACE:-1800}
LOG=results/corpus.log
sleep "$DELAY"
n0=$(grep -c "rc=" $LOG)
echo "$(date +"%m-%d %H:%M:%S") pause requested; stopping at the next case boundary" >> $LOG
end=$(( $(date +%s) + GRACE ))
while [ "$(grep -c "rc=" $LOG)" -le "$n0" ] && [ "$(date +%s)" -lt "$end" ]; do sleep 10; done
systemctl --user stop accelfoam-corpus accelfoam-corpus-pass2
rm -rf /tmp/accelfoam_smoke_* /tmp/accelfoam_axb_* /tmp/accelfoam_confirm_*
echo "$(date +"%m-%d %H:%M:%S") === PAUSED (restart: see README 'Resume')" >> $LOG
