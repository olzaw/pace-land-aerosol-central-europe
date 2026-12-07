# pace-land-aerosol-central-europe

Code for the collocation and analysis of the NASA PACE land aerosol products over Central Europe
(10–30°E, 45–58°N, 5 March 2024 – 30 August 2026):

- **OCI** Unified Aerosol Algorithm (UAA), `PACE_OCI_L2_AER_UAA`, version 3.1
- **SPEXone** RemoTAP land, `PACE_SPEXONE_L2_AER_RTAPLAND`, version 4.0
- **HARP2** FastMAPOL land, `PACE_HARP2_L2_MAPOL_LAND`, version 4.0

evaluated against AERONET Version 3 (Level 1.5), against each other on common pixels, and in terms of
spatial and temporal coverage.

The code accompanies the paper:

> Zawadzka-Mańko, O.: Accuracy, surface sensitivity and coverage of PACE land aerosol retrievals:
> A comparative assessment of OCI, SPEXone and HARP2, submitted to *Remote Sensing of Environment*.

No satellite or AERONET data are distributed with this repository. All input data are public and are
downloaded by the scripts (NASA Earthdata login required, see below). The 168 collocations of the common
sample used in the paper are provided in `results/supplementary_collocations.csv`.

## Installation

```
conda env create -f environment.yml
conda activate pace-land-aerosol
```

or `pip install -r requirements.txt` (reading the MODIS MCD12C1 HDF4 file additionally needs `pyhdf` or GDAL).

**Earthdata login.** Downloading PACE and MODIS data requires a free account at
<https://urs.earthdata.nasa.gov>. At the first download the scripts ask for the login and password and
store them in `~/.netrc` (via `earthaccess`); credentials are never written to this repository.
Alternatively, run `python pace_pipeline.py login` once.

## Workflow

All commands are run from the repository directory. Intermediate files go to `output/`, downloaded
granules to `data/` (both are set in `pace_pipeline.py` and can be changed in `config.json`).

### 1. Granules, AERONET and collocations

```
python pace_pipeline.py granules            # granule metadata of the three products in the domain
python pace_pipeline.py aeronet             # AERONET sites and direct-sun AOD (Level 1.5)
python pace_pipeline.py aeronet_extra       # AERONET SDA and inversions
bash run_sensitivity.sh                     # collocation: reference run + 5 sensitivity variants
```

`run_sensitivity.sh` downloads the granules (on the first run) and writes `output/matchups_full*.csv`
(collocations with AERONET within 25 km and ±30 min, SPEXone as collocation reference) and
`output/satsat_full.csv`. The variants use `config_r15.json`, `config_r35.json`, `config_dt15.json`,
`config_dt60.json` and `config_harp_q01.json` (with `products_harp_q01.json`).
Product collections, versions, variables and quality filters are defined in `products.json`.
The granule search covered the period up to 20 November 2026 (`config.json`); at the time of the analysis,
standard-processing granules of all three products were available up to 30 August 2026.

AERONET Level 2.0 (for the comparison of Levels 1.5 and 2.0):

```
python pace_pipeline.py --config config_l20.json aeronet
python pace_pipeline.py --config config_l20.json collocate --ref SPEX_RTAP --tag full_l20
python aeronet_l15_vs_l20.py output/matchups_full.csv output/matchups_full_l20.csv
```

### 2. Analysis of the collocations

```
python matchups_stats.py output/matchups_full.csv results_stats
python matchups_diagnostics.py output/matchups_full.csv results_diagnostics
python harp2_surface.py output/matchups_full.csv
python bootstrap_ci.py output/matchups_full.csv
python matchups_models.py output/matchups_full.csv results_matchups_models
python sensitivity_stats.py --dir output --out results_sensitivity
python site_map.py output/aeronet_sites.csv output/matchups_full.csv fig01_study_area
```

### 3. Pixel-level comparison

```
python pace_pipeline.py pixelpairs --ref SPEX_RTAP          # resumable
python pace_pipeline.py pixelpairs --ref SPEX_RTAP --merge  # -> output/pixelpairs_SPEX_RTAP_r5.csv.gz
python landcover_mcd12c1.py download
python landcover_mcd12c1.py prepare landcover/MCD12C1.A2024001.061.*.hdf
python landcover_mcd12c1.py attach output/pixelpairs_SPEX_RTAP_r5.csv.gz
python pixelpairs_stats.py output/pixelpairs_SPEX_RTAP_r5_lc.csv.gz --out results_pixelpairs
python pixelpairs_model.py output/pixelpairs_SPEX_RTAP_r5_lc.csv.gz --out results_pixelpairs
```

### 4. Coverage

```
python pace_pipeline.py coverage                 # download -> count -> delete, resumable
python coverage_analysis.py --land-mask mcd12c1 --min-land-frac 50 --out results_coverage
```

## Scripts and their results in the paper

| Script | Results in the paper |
|---|---|
| `pace_pipeline.py` | granule search, download, collocation, pixel pairs, coverage counts (input to all analyses) |
| `run_sensitivity.sh`, `config_*.json`, `products*.json` | reference collocation and sensitivity variants |
| `site_map.py` | Fig. 1 |
| `matchups_stats.py` | Fig. 2–4; collocation sample and AOD statistics tables |
| `matchups_diagnostics.py` | Fig. 5–8; spectral, particle-size, absorption and microphysical comparison |
| `harp2_surface.py` | Fig. 9 |
| `sensitivity_stats.py` | Fig. 10; sensitivity table |
| `bootstrap_ci.py` | 95 % confidence intervals (day-block bootstrap) |
| `matchups_models.py` | GCOS accuracy fractions, coarse mode at 500 nm, bias versus surface, multivariate model, supplementary table |
| `aeronet_l15_vs_l20.py` | comparison of AERONET Levels 1.5 and 2.0 |
| `landcover_mcd12c1.py` | MODIS MCD12C1 land cover for the pixel pairs and the land mask |
| `pixelpairs_stats.py` | Fig. 11–12; pixel-level difference and land-cover tables |
| `pixelpairs_model.py` | pixel-level multivariate model |
| `coverage_analysis.py` | Fig. 13–14; coverage table |

## Data sources

- PACE Level-2 data: NASA Ocean Biology DAAC,
  OCI UAA V3.1 (doi:10.5067/PACE/OCI/L2/AER_UAA/3.1),
  SPEXone RemoTAP land V4.0 (doi:10.5067/PACE/SPEXONE/L2/AER_RTAPLAND/4.0),
  HARP2 FastMAPOL land V4.0 (doi:10.5067/PACE/HARP2/L2/MAPOL_LAND/4.0); downloaded 6–27 November 2026.
- AERONET Version 3: <https://aeronet.gsfc.nasa.gov>
- MODIS MCD12C1 V061: NASA LP DAAC (doi:10.5067/MODIS/MCD12C1.061)

## License

MIT (see `LICENSE`). If you use the code, please cite it using the metadata in `CITATION.cff`
(Zenodo DOI given in the release).
