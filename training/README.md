# How the building model was trained

You do not need this folder to use the tool. The trained model is in `tool/data/buildings.npz`. This is for people who want to check the model or make a better one.

| File | What it does |
| --- | --- |
| `cities.csv` | 166 areas of 10 × 10 km around the world. 160 were used for training. Six were only used for the test, in San Francisco, Washington DC, Phoenix, Valencia, Jeddah and Riyadh. Another part of Jeddah and of Riyadh was used for training. |
| `make_data.py` | Reads up to eight Sentinel-2 images of every area, the buildings and heights of two open building maps, and images from six years before |
| `network.py` | The model, with 6.0 million parameters |
| `train.py` | Trains it, and tests it on the six areas every 40 minutes |
| `export.py` | Writes the file for the tool and checks that both give the same answer |
| `heights.py`, `microsoft.py` | Read two world data sets of building heights. They are compared with the model in the test. The second also shows where the building maps are incomplete. |

You need Python 3.10 or newer with `torch`, `numpy`, `scipy`, `opencv-python-headless` and `requests`, and a graphics card with 8 GB.

```
python make_data.py data
python train.py data 6 model.pt
python export.py model.pt ../tool/data/buildings.npz
```

The data take about 16 GB on disk and two or three hours to make. The version in the tool learned for 5.5 hours (about 85,000 steps) on an NVIDIA RTX 4060 Laptop. It learned the first two hours from labels that were not cleaned yet, and the rest from the cleaned ones.

## The labels

The images are of 2025 and 2026. The labels come from the Overture building map of December 2026. A map is never quite right, so the labels are improved before and during the training:

- **Missing buildings.** The second building map of the tool adds outlines where the first shows nothing. Empty land counts only where both maps together have at least half of the buildings that Microsoft's world data set sees.
- **Buildings that are gone.** Two of the newest images, some weeks apart, are compared with images of the same season six years before. Where the ground lost its edges and shadows in both, the buildings are taken out of the labels. That is 0.7% of the mapped buildings in all areas together, but 31% in the south of Jeddah and 8% in Mecca. Two days are needed because one can be hazy or white with snow. Places that changed in another way are not used.
- **Maps that lie beside the images.** The map and the images can be some metres apart. During the training, every square of 640 m is moved by up to 7.5 m to where it fits best.
