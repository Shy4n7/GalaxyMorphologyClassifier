<img width="1774" height="887" alt="GalaxyClassifier banner" src="https://github.com/user-attachments/assets/8f07238f-e728-4e85-87bf-2568d832b303" />

# GalaxyClassifier

**Sorts galaxy images into 10 shape classes with three PyTorch models, and shows which parts of the image each model used.**

![One example image from each of the 10 classes](docs/classes.jpg)

## Features

- **Three models vote** on every image: ConvNeXt-Tiny, ResNeXt-50 and DenseNet-161
- **Test-time augmentation**: each model sees 8 flipped and rotated copies, and the results are averaged
- **Grad-CAM heatmaps** that show where each model looked
- **Web page and JSON API** served by one Flask app
- **Training that fits in 4 GB of GPU memory**, using mixed precision and gradient accumulation

## Results

Accuracy on a held-out 15% test set from Galaxy10 DECaLS, with 8-view test-time augmentation:

| Model | Parameters | Test accuracy |
|---|---|---|
| **ConvNeXt-Tiny** | 28M | **87.97%** |
| ResNeXt-50 (32x4d) | 23M | 86.40% |
| DenseNet-161 | 27M | 86.28% |

The three models combined were not scored, so there is no accuracy figure for the full ensemble.

### Accuracy per class

| Class | Test accuracy |
|---|---|
| Edge-on without bulge | 96.7% |
| Round smooth | 95.7% |
| Edge-on with bulge | 95.4% |
| Cigar-shaped smooth | 94.0% |
| Merging | 93.2% |
| In-between round smooth | 91.8% |
| Unbarred tight spiral | 87.2% |
| Barred spiral | 84.4% |
| Unbarred loose spiral | 75.4% |
| Disturbed | 65.4% |
| **Average of the 10 classes** | **87.92%** |

Disturbed galaxies are the hardest class.

![ResNeXt-50 training curves](plots/training_v3_resnext50_224_20260410_161557.png)

## How it works

```mermaid
flowchart LR
    A[Galaxy image] --> B[Resize to 224 x 224 and normalize]
    B --> C[8 flips and rotations]
    C --> D[ConvNeXt-Tiny]
    C --> E[ResNeXt-50]
    C --> F[DenseNet-161]
    D --> G[Weighted average of probabilities]
    E --> G
    F --> G
    G --> H[Predicted class]
```

Each model starts from ImageNet weights and is trained separately with:

- weighted sampling, so rare classes appear as often as common ones
- a cosine learning rate with warm restarts
- the first layers frozen until epoch 20
- mixed precision and an effective batch size of 64

**Data:** [Galaxy10 DECaLS](https://astronn.readthedocs.io/en/latest/galaxy10.html), 17,736 images in 10 classes, split into 70% training, 15% validation and 15% test.

## Tech stack

Python, PyTorch, torchvision, Flask, pytorch-grad-cam, scikit-learn, pytest

## How to run

**The trained weights are not in this repository.** Without them the server starts, but it cannot classify images. Train at least one model first.

### 1. Install

```bash
git clone https://github.com/Shy4n7/GalaxyMorphologyClassifier.git
cd GalaxyMorphologyClassifier
pip install -r requirements.txt
```

### 2. Train

Download `Galaxy10_DECals.h5` from [astroNN](https://astronn.readthedocs.io/en/latest/galaxy10.html) into `data/`, then run:

```bash
python src/train_optimized_v3.py --model convnext --size 224 --epochs 80
python src/train_optimized_v3.py --model resnext50 --size 224 --epochs 80
python src/train_optimized_v3.py --model densenet161 --size 224 --epochs 80
```

The best weights are saved to `models/`. I trained on an RTX 3050 laptop GPU with 4 GB of memory; each model used about 1.2 GB.

### 3. Start the server

```bash
python src/inference_server.py
```

Open `http://localhost:8080/classifier`. The server uses whichever of the three models it finds.

| Endpoint | Method | What it does |
|---|---|---|
| `/api/predict` | POST | Classifies an uploaded image (form field `image`) |
| `/api/gradcam` | POST | Returns Grad-CAM heatmaps |
| `/api/health` | GET | Lists the loaded models |
| `/api/gpu-stats` | GET | Shows GPU memory use |

### Run the tests

```bash
pytest
```

The first run downloads ImageNet weights.

## Limitations

- The ensemble's own accuracy has not been measured.
- The weights are not published, so the results cannot be checked without training.
- Uploading a file that is not an image returns a server error (500).

## What I learned

- Class balance matters. Overall accuracy hides that disturbed galaxies are only right about two times in three.
- A small GPU is enough if you use mixed precision and build up gradients over several small batches.
- Each model type needs a different layer for Grad-CAM, and the image must be un-normalized before the heatmap is drawn on it.
- An ensemble needs its own test score. The scores of its members do not tell you how it performs.

## License

[MIT](LICENSE)
