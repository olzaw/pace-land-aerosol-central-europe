#!/bin/bash
# Sensitivity tests of the collocation, run one after another on already downloaded files (no new downloads).
# Run:  nohup bash run_sensitivity.sh > sensitivity.log 2>&1 &
set -e
# 1. main run (including HARP2 and SPEXone surface variables)
python pace_pipeline.py collocate --ref SPEX_RTAP --tag full --restart
# 2. variants
python pace_pipeline.py --config config_r15.json      collocate --ref SPEX_RTAP --tag full_r15      --restart
python pace_pipeline.py --config config_r35.json      collocate --ref SPEX_RTAP --tag full_r35      --restart
python pace_pipeline.py --config config_dt15.json     collocate --ref SPEX_RTAP --tag full_dt15     --restart
python pace_pipeline.py --config config_dt60.json     collocate --ref SPEX_RTAP --tag full_dt60     --restart
python pace_pipeline.py --config config_harp_q01.json collocate --ref SPEX_RTAP --tag full_harp_q01 --restart
for t in full full_r15 full_r35 full_dt15 full_dt60 full_harp_q01; do
  python pace_pipeline.py summary --tag $t > /dev/null
done
echo "DONE: output/matchups_full*.csv"
