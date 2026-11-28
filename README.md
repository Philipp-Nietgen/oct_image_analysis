# OCT Image Analysis: reproducing and extending Kermany et al. (2018)

Machine Learning final project (Insper), Philipp and Tristan.

| Notebook | Content |
|---|---|
| `01_kermany_reproduction.ipynb` | Reproduction of Kermany et al. (2018): frozen Inception V3 (Google 2015 graph) + one softmax layer, binary models, limited model, comparison with the six experts, occlusion maps |
| `02_beyond_kermany.ipynb` | Beyond the paper: ViT-L (ImageNet-21k) and RETFound-OCT frozen features, fine-tuning (RETFound, Inception V3), CNN from scratch, label efficiency, autoencoder anomaly detection, ablations |

## How the notebooks work

Both notebooks have two steps:

| | Step 1: training | Step 2: analysis |
|---|---|---|
| Where | Google Colab, T4 GPU | anywhere (locally or Colab), no GPU, no dataset |
| Needs | the dataset, downloaded **once** to `MyDrive/kermany_cache` and reused afterwards | only `models/` from this repo |
| Produces | trained **parameters** + test-set predictions (a few MB), downloaded as a zip | tables and figures |

Large intermediate files (dataset ~6.6 GB, frozen features ~900 MB) only live in the Google Drive cache and are never committed.
Outside Colab the Step 1 cells skip themselves, so *Run all* locally only runs the analysis.

## Training (Colab)

1. **01:** open `01_kermany_reproduction.ipynb` with the *Open in Colab* button (T4 GPU is preselected), *Runtime → Run all*, allow Drive access.
   First run ~1 to 1.5 h (dataset download + feature extraction, both cached on Drive), later runs ~15 min.
   At the end `models.zip` is downloaded: unzip it into `models/`.
2. **02:** needs `features_2015.npz` from 01 on Drive. For D (RETFound fine-tuning) store a Hugging Face read token as Colab secret `HF_TOKEN`
   (accept the terms on https://huggingface.co/YukunZhou/RETFound_mae_natureOCT first, switch on notebook access); without it D is skipped.
   Open `02_beyond_kermany.ipynb` in Colab, *Runtime → Run all*. First run ~2 to 2.5 h (ViT and RETFound features are extracted once and cached on Drive).
   Every finished run is stored on Drive at once, so a disconnected session continues where it stopped (`FORCE = True` retrains everything).
   At the end `models_02.zip` is downloaded: unzip it into `models/`.
3. In Colab, *File → Download → .ipynb* for both notebooks (executed, with outputs) and replace the files here. Commit and push.

## What is in `models/` after training

```
models/
  splits.npz                  tr / val / lim index sets shared by all models
  classifiers.joblib          01: trained softmax layers (full, 3 binary, limited) + training curves
  test_features.npz           01: Inception bottlenecks of the 1,000 test images
  occlusion.npz               01: occlusion maps
  results/
    <name>.npz                test-set probabilities of every model (what the analysis reads)
    <name>.joblib             02: trained softmax layer of each linear head A/B/C
    <name>.pt                 02: trained weights (fp16) of E (Inception fine-tuned) and H (CNN from scratch)
    autoencoder.pt            02: trained autoencoder G
    <name>_log.csv            02: training logs, label_efficiency.csv
```

D's fine-tuned weights (~200 MB) exceed GitHub's 100 MB file limit and stay on Drive (`kermany_cache/checkpoints_02`); its predictions are in `models/results/`.

## Analysis (local)

```
uv sync
```
Open a notebook in VS Code with the `.venv` kernel and *Run all*.

## References

- Kermany, D. S. et al. *Identifying medical diagnoses and treatable diseases by image-based deep learning.* Cell 172, 1122–1131 (2018).
- Zhou, Y. et al. *A foundation model for generalizable disease detection from retinal images.* Nature 622, 156–163 (2023).
