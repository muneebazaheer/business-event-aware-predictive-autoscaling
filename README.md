# Business Event-Aware Predictive Autoscaling for Reducing SLO Violations and Resource Over-Provisioning in Cloud Systems

## Reproduction package · beapas-r5.0.0

This is a self-contained snapshot of the simulator source, fitted archetype baseline, experiment drivers and analysis inputs for the R5 revision. No overlay or GitHub checkout is needed. The Git tag is local to the included bundle. It does not claim a public release or publication. The code uses a CPU queue simulation. No live cluster is contacted.

### Run from a fresh extraction

Use Linux or WSL, Python 3.12 and a C++17 compiler (tested with g++ 14). Use a clean virtual environment. LightGBM needs the OpenMP runtime. The model encoder is the original project's serialized scikit-learn file. Only load trusted model files. Check SHA256SUMS in the extracted tree before regenerating files.

    sha256sum -c SHA256SUMS
    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    bash reproduce.sh audit
    bash reproduce.sh rerun

Audit uses the attached CSVs, recreates R5 figures and LaTeX tables in generated/, computes paired intervals, compares the engines and runs regression tests. Rerun also regenerates all R5 simulations, writing over the working results. Both commands accept a second argument for the output directory, e.g. a copy of the Overleaf project. Run in a copy to preserve the snapshot. Tests read the generated evidence files. No raw downloads are required for R5. The code uses up to six workers. The executable library is compiled locally and omitted from the archive.

### Reading the results

All paths below are relative to results/r5/. SLO values are percentages, deltas are percentage points, latency is in seconds and cost is allocated pod-minutes over minutes 60–110. Time intervals are left-closed and right-open. All papers' controller names map to the policy keys in examples/r5_report.py. The default is target 0.70, minimum 2 and headroom 0.

- grid.csv contains 3,360 configuration rows for seeds 100–109. parity.csv checks the earlier four-policy sweep, seven distinct fixed policies and the fresh exact-match SimPy rows. These checks overlap. The two original look-ahead labels cover the same minute bins. The proportional controller is a separate policy.
- calibrate.csv has 7,320 rows for three policies, 61 targets from 0.30 through 0.90 inclusive, two minimum counts, two headroom levels and ten accurate-event seeds. Restricting to constant per-seed cost left only 210 in common. Among matching zero-headroom settings we chose 0.31/3 for reactive and 0.40/2 for both event-based methods before evaluating new seeds. This was a design choice among ties.
- holdout.csv has 8,960 rows for seven scenarios, 20 seeds (8100–8119), eight settings and eight policies. Each configuration is evaluated on the identical event stream within a scenario and seed. Equivalent target arrays reuse the same deterministic queue calculation. Rows are not independent observations. settings.csv and fronts.csv contain measured means and the within-policy nondominated subset. Identical outcomes may coincide.
- direct.csv has 60 SimPy replications of the prespecified match and 140 SimPy peak-oracle runs. The 60 overlap the grid. matched_means.csv combines the matched comparison with both oracles. The peak oracle uses true service durations and arrivals to size for the maximum no-wait occupancy over each 90-second horizon. Its confirmed violation count equals the finite-horizon service bound on these replays. This certifies the reliability endpoint, not minimum resource use.
- hindsight.csv chooses the best measured setting within each replay's cap, including the privileged rate comparator. It excludes the separate peak oracle. Caps are 210 and the realised default BEAPAS cost. The selection uses outcomes, so it cannot represent an online policy. hindsight_means.csv reports mean actual consumption as well as violations.
- fixed_means.csv and fixed_ci.csv cover all 63 scenario/policy combinations, including the independent peak oracle. paired.csv subtracts each comparator from verified BEAPAS. condition_intervals.csv and condition_paired.csv extend these reports to individual settings and earlier experiments. Intervals are unadjusted two-sided Student t intervals over paired seeds or distinct windows. The same seed may occur in several scenarios. Do not pool them. REES46 day-level intervals are in each monthly folder.
- timing.csv combines 1,080 prior rows with 1,440 additional SimPy evaluations at 1, 3, 4 and 6 minutes. lead_summary.csv reports the first sampled lead with mean violations strictly below 1%. An empty value means the criterion was never reached. The indicator is descriptive.

### Exhibit map

| Manuscript exhibit | Driver in examples/ or source | Evidence under results/ |
| --- | --- | --- |
| Table I, prior work | Manually synthesised from cited sources in main.tex | No simulation |
| Table II, initial synthetic results | revision_pilot.py | pilot_trials.csv |
| Table III, equal cost | r5_holdout.py, r5_report.py | r5/direct.csv, r5/hindsight.csv, r5/matched_means.csv |
| Table IV, Azure | select_azure_windows.py, revision_extended.py trace | azure_windows.csv, trace_trials.csv |
| Table V, REES46 | rees_counts.py, rees_replay.py, rees_report.py | rees_YYYY_MM/trials.csv, paired.csv |
| Table VI, retail-calibrated Azure | retail_calibration.py, retail_azure_replay.py | r2_retail/retail_test_trials.csv |
| Table VII, verification | revision_verification.py | verification_trials.csv |
| Table VIII, all policies | r5_holdout.py, r5_report.py | r5/fixed_means.csv, r5/fixed_ci.csv |
| Figure 1, architecture | LaTeX in main.tex, label fig:overview | Conceptual schematic |
| Figure 2, Pareto fronts | r5_report.py | r5/settings.csv, r5/fronts.csv |
| Figure 3, Azure comparison | plot_r1_figures.py | trace_trials.csv |
| Figure 4, retail estimates | r2_analysis.py | r2_retail/retail_store_day.csv, retail_selected.csv |
| Figure 5, timing | revision_r2_supplement.py, r5_timing.py, r5_heatmap.py | r5/timing.csv |
| Figure 6, delayed surge | revision_verification.py, plot_r1_figures.py | verification_timeline.csv |

### Rebuild earlier evidence if needed

R5 retained earlier results. These commands are optional and produce historical outputs in their own directories. Use the supplied aggregate windows and ratios for replay. Replace PATH with the local data directory only when rebuilding from raw data.

    python examples/revision_pilot.py --seeds 10 --first-seed 100 --workers 3
    python examples/revision_extended.py --kind pareto --workers 3
    python examples/revision_extended.py --kind sensitivity --workers 3
    python examples/revision_extended.py --kind trace --trace-file results/azure_windows.csv --workers 3
    python examples/revision_verification.py
    python examples/revision_r2_full_comparison.py
    python examples/revision_r2_supplement.py timing --workers 5
    python examples/retail_azure_replay.py --workers 5
    for m in 10 11 12 1 2; do python examples/rees_replay.py "$m" --workers 5; done
    python examples/rees_report.py generated
    python examples/november_profile.py
    python examples/plot_r1_figures.py generated
    python examples/r2_analysis.py generated

The initial runners use results/revision_pilot/trials.csv, results/r1_KIND/trials.csv and results/r1_verification/{trials,timeline}.csv. Their archived equivalents use flat names pilot_trials.csv, KIND_trials.csv and verification_{trials,timeline}.csv. To rebuild the historical chain, copy the newly generated files to these equivalents before running downstream scripts. The initial JSONL writer rounds numeric fields. Earlier plots of the six-setting grid and sparse timing grid are superseded by R5. Historical classification in the appendix is a separate pilot, not rerun for this revision. The bundled model is sufficient for evaluation.

### Original data

No raw customer files, orders or session IDs are included. Dataset use is subject to each provider's terms. The public sources are identified in the manuscript. Azure and REES46 histories are rescaled backgrounds for synthetic events. FreshRetailNet predicts sales, and conversion to request intensity is an assumption. The datasets are not linked observations.

- Azure Functions Trace 2019, invocation files d11–d13. Rebuild with python examples/select_azure_windows.py PATH results/azure_windows.csv. The window manifest is included.
- FreshRetailNet-50K training and evaluation files. Rebuild with python examples/retail_calibration.py PATH/train.parquet PATH/eval.parquet results/r2_retail. See retail_manifest.json for input fingerprints and exclusions.
- REES46 cosmetics, October 2019 to February 2020. For each file run e.g. python examples/rees_counts.py 11 PATH/2019-Nov.csv results/rees_2019_11. Monthly audit.json files list checksums. The five window files cover 152 days. Each daily background is replayed with four policies under four scenarios. Calendar peaks are not proof of a store campaign.
