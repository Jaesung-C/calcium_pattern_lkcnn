# calcium_patter_lkcnn

Minimal upload package.

## Files
- `main_experiment.ipynb`
- `main_syn.ipynb`
- `data/processed_data.csv`
- `lkcnn_storage/`
- `machines/`
- `utils/`

## main_syn behavior
`main_syn.ipynb` has two separate output cells:
- Cell 1: noiseless-train -> noiseless-test confusion matrix
- Cell 2: cumulative (original noisy case) confusion matrix

## Required test data layout
`main_syn.ipynb` reads an unzipped folder dataset (not `test_npz` files).

Expected structure:
- `data/test/Vinf/x.npy`
- `data/test/Vinf/y.npy`
- `data/test/V8/x.npy`
- `data/test/V8/y.npy`
- `data/test/V7/x.npy`
- `data/test/V7/y.npy`
- `data/test/V6/x.npy`
- `data/test/V6/y.npy`
- `data/test/V5/x.npy`
- `data/test/V5/y.npy`

## Optional train data layout (for creating new kernels)
If you want to build missing checkpoints directly in `main_syn.ipynb`, add:
- `data/train/Vinf/x.npy`
- `data/train/Vinf/y.npy`
- `data/train/V8/x.npy`
- `data/train/V8/y.npy`
- `data/train/V7/x.npy`
- `data/train/V7/y.npy`
- `data/train/V6/x.npy`
- `data/train/V6/y.npy`
- `data/train/V5/x.npy`
- `data/train/V5/y.npy`

In notebook config:
- change `KERNEL_SIZE` (example: `27`)
- set `AUTO_TRAIN_IF_MISSING = True`
- run cells

## Data preprocessing
Raw calcium traces are Fura-2 ratio time series from public datasets reported in the manuscript:
- Dryad (Emfinger et al.): DOI `10.5061/dryad.j0zpc86jc`
- Mendeley Data (Emrich et al.): DOI `10.17632/9dtvhhkzdz.1`

For this release, ratio signal `R` is converted to approximate Ca2+ signal with:
- `C = 0.285 * 2 * (R - 0.2) / (3 - R + 1e-8)`

Each trace is then linearly interpolated to 1000 points and saved in `data/processed_data.csv`.
