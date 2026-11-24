# Data (local only, not committed)

See **"Adding data"** in the main [README](../README.md) for how to shoot, name, log, and label photos.

- `raw/`: single-person photos, `<person>_<garments>_<setting>_<NN>.jpg` (e.g. `arun_g02-g05_outdoor_03.jpg`)
- `enrollment/`: one face photo per person (`arun.jpg`)
- `labels/`: hand-labeled masks, `<photo_stem>__<category>.png`; `labels/raw/` holds the exported polygon JSON
- `garment_log.csv`: ground truth (this IS committed)
