# Dataset preparation

The original UFPR-ALPR dataset is kept in `data-source/`. Run the following
command from the repository root to create rectified plate crops:

```bash
uv run python data_manager.py
```

The output is written to `data/`, split into `training`, `validation`, and
`testing`. Each crop is rectified using the four annotated plate corners,
resized to 48 pixels high, and saved with its aspect ratio preserved. Crop
widths therefore vary. `data/labels.csv` maps each crop to its plate text.

Motorcycle plates (two-row, 30 of 150 tracks, 900 of 4500 images) are
skipped by default, leaving 3600 car crops. Pass `--include-motorcycles` to
keep them.

`notebooks/01_inspect_crops.ipynb` explains why 48 px was chosen: it analyses
plate and character sizes in the source frames and compares candidate
heights. To use another height, run
`uv run python data_manager.py --height 64`. The command does not overwrite an
existing `data/` directory.