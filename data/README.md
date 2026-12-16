# Data

The data belong to the CREATE Lab (EPFL) and are included with their permission. Unzip them here (`cd data && unzip MLdata-20261121.zip`) so that you get:

```
data/MLdata-20261121/
├── 01-classification/      0_rest.txt ... 7_inflaterboth.txt
├── 02-bending-up-angle/    0.txt ... 6.txt, 00.txt
├── 03-bending-down-angle/  0.txt ... 6.txt, 00.txt
├── 04-inflation/           <repetition>-<kPa>.txt  (1-00.txt ... 3-25.txt)
├── 05-inflation-bending/   bent and inflated recordings (used by inflation/)
├── 06-hysteresis/          45degree_20261209_165410/, 45degree_20261209_170243/, 90degree_20261209_170832/
└── 07-repeatability/       high force_20261208_150742_20261209_172033/
```

`05-inflation-bending/`, `06-hysteresis/` and `07-repeatability/` were recorded by the CREATE lab in December 2026. Each `06-` and `07-` recording folder contains `eit.txt`, `motor.csv`,
`pressure.csv`, `events.csv` and `meta.json`; they are only used by `bending/`.

Another location works too: `python run.py --data-dir /path/to/MLdata-20261121`.
The `bending/` scripts always read `data/MLdata-20261121/` (set by `data_dir` in `bending/helpers.py`).