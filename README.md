# License plate OCR

Classical OCR for Brazilian license plates (UFPR-ALPR). See `docs/konspekt.md`
for the project outline.

## Data

The original UFPR-ALPR dataset is kept in `data-source/` (not in git). All
4500 images are used: 3600 car plates (one row) and 900 motorcycle plates
(two rows: 3 letters above 4 digits). The layout is recognised from the plate's
aspect ratio (`TWO_ROW_MAX_ASPECT` in `config.py`).

Nothing is preprocessed to disk. `data_manager.py` reads the annotations
(`load_samples`) and keeps only a small region around each plate in memory
(`load_plate_regions`). Plates are rectified on the fly with their four
annotated corners (`rectify_region`). Car plates are resized to 48 px high
and motorcycle plates to 76 px, so that characters are about 27 px high in
both. `notebooks/01_inspect_crops.ipynb` (in Polish) explains the choice.

## Character segmentation

`segmentation.py` implements classical segmentation: CLAHE, Otsu in both
polarities, connected components, and vertical projection. Two-row plates
are first cut into rows by horizontal projection.
`evaluate_segmentation.py` compares the result with the annotated character
boxes:

```bash
uv run python evaluate_segmentation.py --split validation
uv run python evaluate_segmentation.py --split training --save-failures /tmp/failures
```

`notebooks/02_segmentation.ipynb` (in Polish) describes the methodology, the metrics, an
ablation study, and an error analysis. Keep `testing` for the final
evaluation.

## Learned segmentation (character centers)

`center_net.py` is a small CNN trained from scratch. It predicts a heatmap of
character centers along each row of characters, plus each character's width,
top, and bottom. On `validation` it segments ~95% of plates correctly, against
76% for the classical method. Training runs from a cache of plate regions
(84 MB), so it also works on a remote machine:

```bash
uv run python train_center_net.py --export-cache cache/regions.pkl
uv run python train_center_net.py --cache cache/regions.pkl --out models/center_net.pt
```

`notebooks/02a_segmentation_cnn.ipynb` (in Polish) describes the method and
the training, compares the result with the classical segmentation, and
analyses the errors. The trained weights are in `models/`.
