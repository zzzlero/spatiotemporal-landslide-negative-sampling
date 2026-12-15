# Spatiotemporal landslide negative sampling

The numbered scripts follow the construction and evaluation workflow. Run them
from this directory. The support modules must remain beside the scripts.

| Step | Script | Purpose |
| --- | --- | --- |
| 0 | `step00_static_audit.py` | Audit static factor correlations and VIF. |
| 0 | `step00_build_kg.py` | Build the grid knowledge graph. |
| 0 | `step00_baseline.py` | Construct G0 training samples. |
| 0 | `step00_published_baselines.py` | Construct the literature-based comparison samples. |
| 1 | `step01_type1.py` | Construct same-grid, different-date Type 1 negatives. |
| 2 | `step02_type2.py` | Construct Type 2 negatives using Type 1 samples and the supplied knowledge graph inputs. |
| 3 | `step03_preprocess.py` | Fit preprocessing on training data and transform fixed splits. |
| 4 | `step04_models.py` | Train five classifiers and evaluate fixed samples and regional warning areas. |
| 5 | `step05_external.py` | Apply frozen models to Nanping. |
| 6 | `step06_paired_evaluation.py` | Calculate paired sample and date-level bootstrap comparisons from saved predictions. |

`metrics.py` contains shared metrics. `type2_support.py` and
`spatial_support.py` contain the spatial and knowledge graph calculations used
by step 2. `training_weight_core.py` aligns optional training weights by sample ID.

## Installation

Use Python 3.9 with the versions in `requirements.txt`, then run
`python -m pip install -r requirements.txt`. GeoPandas and Rasterio require
working GDAL/PROJ installations. A compatible Conda environment may help.
Use `python step01_type1.py --help` or the corresponding step name to inspect
arguments. Study-specific defaults and input column names are retained.

## Inputs and order

1. Prepare the fixed positive split, baseline training data, grid shapefile,
   static feature table and daily rainfall rasters. Pass their paths to step 1
   using `--train-positive`, `--master-positive`, `--baseline-train`,
   `--grid-shp`, `--static-table` and `--rain-dir`. Set `--output-dir`,
   `--frozen-threshold-path` and `--rain-cache-path` to writable locations.
2. Run step 2 with `--type1-train-file`, `--type1-result-dir`,
   `--public-eval-dir`, `--master-positive`, `--grid-shp`, `--static-xlsx`,
   `--rain-tif-dir`, `--kg-edge`, `--kg-attr-stats`, `--kg-grid-map` and
   `--output-dir`. The graph inputs must already exist.
   Optionally supply `--rain-thresholds-csv` with one row of
   `q25,q50,q75,max,count` to reuse archived training thresholds. Otherwise
   the thresholds are calculated from the supplied positive rainfall records.
   Use `type2_rain_thresholds_G2.csv` for G2 and
   `type2_rain_thresholds_G3.csv` for G3 to match the archived runs.
3. Prepare each method's fixed training and evaluation CSVs in the expected
   project format. Run `python step03_preprocess.py --base-dir PATH` on a
   separate working directory for each method. `--check-only` checks inputs
   without writing outputs. Existing output files are not overwritten.
4. Run `python step04_models.py --base-dir PATH --output-dir NEW_PATH` for
   each method. Supply `--full-area-dataset` and `--full-area-status` for
   regional evaluation. Set `--method-name G0` (or G1, G2, G3) to label
   outputs explicitly when legacy input metadata contains an outdated name.
   The script expects the prepared preprocessing bundle.
5. Copy `methods.example.json` to `methods.json` beside the scripts and set
   the `bundle` and `model_root` paths for G0, G3, LWP-ST-adapt and
   HCS-control-adapt. Run `python step05_external.py --data-dir PATH
   --output-dir NEW_PATH`. The config paths are resolved relative to the
   configuration file unless absolute. Load only trusted model files.
6. Run `python step06_paired_evaluation.py --samples G0_CSV G1_CSV G2_CSV G3_CSV
   --region G0_DAILY G1_DAILY G2_DAILY G3_DAILY --output-dir NEW_PATH`.
   Use the `02_sample_test_predictions.csv` and
   `03A_area_rank_positive_days.csv` files from each step 4 run. Set the four
   step 4 method names to G0–G3. A single combined CSV is also accepted for
   each argument.
   Prediction columns are `sample_id`, `y_true`, `method`, `model` and
   `probability`. Regional columns include `method`, `model`, `event_date`,
   `n_slide_grids` and the area metrics listed in the script.

Preprocessing tables use `unique_id`, `滑坡发生时间`, `有无滑坡`, seven daily
rainfall columns (`前6日降雨` through `当日降雨`) and the static feature columns
in `step03_preprocess.py`. Keep grid IDs as strings. The Nanping input directory
requires `南平网格静态特征与面积.csv`, `南平正样本网格日期.csv`,
`南平事件日期.csv`, `南平事件日全域7日降雨.npz` and `build_audit.json`.

The input files are not distributed. Obtain permissions from their providers.
The package does not reproduce all supplementary sensitivity experiments.
It includes the construction and evaluation routines, not private data or
trained models. Verify the input schema, coordinate reference systems and units
before running. Do not reuse an output directory containing results you want to keep.

PR-AUC uses trapezoidal integration of the precision-recall curve. Spatial-AUC
integrates the landslide-grid POD curve over 201 area budgets. Fixed-area
POD uses slide counts, so the two metrics can differ in their counting unit.
Spatial-AUC breaks tied scores by input row order. The external summary pools detected
and observed grid-date counts for each model. Sample bootstrap resamples within
classes and regional bootstrap resamples dates. The five-model mean is the
arithmetic mean of model-level metrics.

The original Nanping event-validation run used 1,000 bootstrap draws, the
step 5 default. The separate supplementary event-group analysis used 10,000.
Set `--bootstrap-iterations 10000` when that number of draws is desired.
Step 5 also reports a 3% area budget, which was not in the original event
validation's 1%, 5%, 10%, 20% set.

When the training table contains `design_weight`, step 3 writes
`train_sample_weights.csv`. Pass it to step 4 using
`--train-sample-weight-csv PATH` for HCS-control-adapt. Without this option,
step 4 trains with equal weights. Weights are aligned by `sample_id`.
Step 6 also writes an exact two-sided McNemar comparison of G3 and G0 at 0.5.
No licence is assigned here. Confirm distribution rights and add a licence
chosen by the rights holders before public release.

## Preparation and alternative screening

Run the preparation scripts before step 1 as needed. Each output directory
must be new. The commands below use placeholder paths.

```text
python step00_static_audit.py --static-table STATIC.csv --output-dir AUDIT
python step00_build_kg.py --grid-table GRID.xlsx --output-dir KG
python step00_baseline.py --train-positive TRAIN.csv --master-positive INVENTORY.csv --partition PARTITION.csv --public-mask MASK.csv --static-table STATIC.xlsx --rain-dir RAIN --output-dir G0
python step00_published_baselines.py --train-positive TRAIN.csv --master-positive INVENTORY.csv --static-table STATIC.xlsx --public-mask MASK.csv --rain-dir RAIN --output-dir LITERATURE
```

The static audit uses complete, valid regional grid cells once each and excludes
constructed negatives. It also reports VIF after removing relief. The graph
builder expects the 15 discretised attributes and either eight neighbour columns
or a neighbour list. Use its entity-edge CSV, attribute statistics and grid
mapping as step 2 inputs. The baseline requires the fixed Type 2 partition with
its boundary audit fields and the public evaluation grid mask. Its
`G0_train.csv` supplies the fixed Type 2 input for step 1. The literature
adapters use the fixed training positives, the full inventory and the public
grid mask. Their enriched outputs include the seven daily rainfall values.
Keep design weights when preprocessing and pass them to step 4 when applicable.

Step 2 defaults to `--screening-variant KG_FULL`. For the structural comparisons
use `KG_NO_NEIGHBOR`, `KG_NO_PAIR` or `KG_ATTR_ONLY`.
Use SUSCEPTIBILITY for the non-KG tabular WoE baseline. It uses training
positives and spatial candidates to bin numerical factors, calculate
smoothed categorical WoE and rank scores with grid-ID tie breaking.
Type 2 candidates are selected within the resulting strata and matched
to rainfall dates. Run variants with separate output directories.

## Constructing G0–G3

Use the same fixed validation and test files for all four groups. Keep each
group's outputs in a separate directory.

- G0 uses `G0_train.csv` from `step00_baseline.py`.
- G1 runs `step01_type1.py` with the G0 training file as `--baseline-train`.
  Use the paper's Type 1 configuration with low/middle/high allocations
  of 45/45/10. The resulting training file supplies Type 1 to G3.
- G2 runs `step02_type2.py` with `--type1-train-file` pointing to G0.
  Pass `--rain-thresholds-csv type2_rain_thresholds_G2.csv`.
- G3 runs `step02_type2.py` with `--type1-train-file` pointing to G1.
  Pass `--rain-thresholds-csv type2_rain_thresholds_G3.csv`.

For step 2, supply the same fixed evaluation directory, inventory, grid,
static table, rainfall directory and graph files to each run. The G2 input
retains the baseline Type 1 rows. Do not resample these rows.

## Input formats

- The Type 2 partition requires `unique_id`, `type2_pool_split`,
  `safe_for_type2`, and longitude/latitude columns. Only safe training
  grids outside the public evaluation mask are eligible. Preserve the
  boundary audit fields supplied with the partition.
- The public mask contains `unique_id`. The graph input needs `unique_id`,
  the 15 discretised environment fields listed in `step00_build_kg.py`,
  and `N`, `S`, `E`, `W`, `NE`, `NW`, `SE`, `SW` or `邻域网格`.
- Fixed validation and test tables require `unique_id`, `滑坡发生时间`,
  `有无滑坡`, the static columns and seven daily rainfall columns listed
  in `step03_preprocess.py`. Use the same files for each group.
- Sanming regional evaluation uses the full-area feature and status inputs
  described by `step04_models.py --help`. Nanping requires the five files
  listed above. Keep grid identifiers as strings and use consistent units
  and coordinate systems.


## Verification notes

The Type 1 and G3 construction outputs reproduced the archived grid-date
selections and model features. G2 and G3 used the same 1,214 Type 2 grids,
but 620 selected dates differed following small differences in rainfall
thresholds. Comparisons between G2 and G3 therefore also reflect these date
changes. The 2022 event evaluation is retrospective because some training
records postdate the event.

The archived G2 and G3 threshold CSVs both contain 607 complete positive
records. Their Q25 values are 53.922412858844574 and 53.92235 mm, respectively.
The CSVs establish the threshold difference. They do not establish why the
underlying rainfall values differ.

## Graph attribute handling

The original graph builder treats the literal Chinese value `无` as missing. This can omit a drainage-density category when it denotes zero drainage density. The builder reports the number of valid attribute states per grid in its summary. Check this convention against the intended meaning of the source categories before changing it.
