# How the building model was trained

You do not need this folder to use the tool. The trained model is in `tool/data/buildings.npz`. This is for people who want to check the model or make a better one.

| File | What it does |
| --- | --- |
| `cities.csv` | 146 areas of 10 × 10 km around the world. 140 were used for training. Six were only used for the test, in San Francisco, Washington DC, Phoenix, Valencia, Jeddah and Riyadh. Another part of Jeddah and of Riyadh was used for training. |
| `make_data.py` | Reads six Sentinel-2 images of every area, and the buildings and heights of the open building map |
| `network.py` | The model, with 3.7 million parameters |
| `train.py` | Trains it, and tests it on the six areas every 15 minutes |
| `export.py` | Writes the file for the tool and checks that both give the same answer |
| `heights.py`, `microsoft.py` | Read two world data sets of building heights. They are compared with the model in the test. The second also shows where the building map is incomplete. |

You need Python 3.10 or newer with `torch`, `numpy`, `scipy`, `opencv-python-headless` and `requests`, and a graphics card with 8 GB.

```
python make_data.py data
python train.py data 3.6 model.pt
python export.py model.pt ../tool/data/buildings.npz
```

The data take about 11 GB on disk and an hour or two to make. The version in the tool learned for 3.6 hours (46,253 steps) on an NVIDIA RTX 4060 Laptop.

The images are of 2025 and 2026. The labels come from the Overture building map of December 2026. Buildings that stand on flat bare ground in every image were taken out of the labels first, because they are gone. Empty land counted only where the map has at least half of the buildings that Microsoft's world data set sees, so the model does not learn the gaps of the map.
