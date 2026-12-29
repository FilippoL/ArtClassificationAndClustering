# ArtClassificationAndClustering

Experiment in finding visually similar artworks: VGG16 features (4096 values per image) indexed with Annoy for nearest-neighbour search.

Status: unfinished experiment from January 2022.

## Stack

Python, TensorFlow/Keras, Annoy, NumPy, pandas, Matplotlib, tqdm.

## Layout

- `preprocessing.py`: loads the images under `data/<folder>/`, runs the model saved in `model/` and writes `all_images.npy` and `images_preds.npz`.
- `main.py`: reads `images_preds.npz` and `nn10000.csv`, then shows each image next to its nearest neighbours. The code that builds the Annoy index and the CSV is in the file but commented out.

## Running

Not runnable as committed: the dataset, the saved model and `nn10000.csv` are not in the repository, `preprocessing.py` refers to `keras` without importing it, and the helper that creates the model in `main.py` uses `ssl` without importing it.

## Licence

[MIT](LICENSE)
