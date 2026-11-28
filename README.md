# Replicating SIGMA: gas-chimney detection with a 2D FaultSeg baseline and a self-attention extension

Course project for **BIOE 6306 Advanced Artificial Neural Networks** (Fall 2026).
Author: Sakina Saifuddin.

I reproduced one result from **SIGMA** (Truong et al., *SIGMA: A Physics-Based Benchmark for Gas Chimney Understanding in Seismic Images*, CVPR 2026, [arXiv:2603.23439](https://arxiv.org/abs/2603.23439)):
the **FaultSeg** baseline on the chimney-detection task (paper: IoU 0.76, Dice 0.86). No training code was released, so I rebuilt FaultSeg in 2D in PyTorch,
then added a self-attention block at the bottleneck as an extension.

## Result (3 seeds each, 50 test images)

| Model | IoU | Dice |
|---|---|---|
| Paper: FaultSeg (Table 2, 100 test images) | 0.76 | 0.86 |
| **Mine: FaultSeg2D (baseline)** | 0.649 ± 0.037 | 0.782 ± 0.029 |
| **Mine: + self-attention (extension)** | 0.642 ± 0.048 | 0.777 ± 0.038 |

I did **not** reproduce the paper's number: my baseline is 0.111 IoU / 0.078 Dice lower, and all three baseline seeds are below the paper's value.
Self-attention made no clear difference (−0.007 IoU, smaller than the seed-to-seed spread). Mean ± standard deviation over seeds.

## What I found about the data
The released Hugging Face dataset (`giabao804/SIGMA`) has 350 files in `train/` and 50 in `test/`, not the paper's 300 / 100.
Hashing the raw arrays shows only 250 of the 350 training files are distinct (100 are exact copies, e.g. `data251.npz` = `data_1.npz`),
and the 50 test images are distinct and not in `train/`. After removing the copies I use 190 training, 50 validation (with a 10-file buffer) and the 50 released test images.
My test set is therefore half the paper's size, so my scores are not exactly comparable with the paper's.

## Repository contents
| Path | What it is |
|---|---|
| `notebooks/01_milestone1_feasibility.ipynb` | Data download, 2D FaultSeg, one timed training step |
| `notebooks/02_milestone2_data_pipeline.ipynb` | Splits with overlap checks, preprocessing, overfit test, timing and memory, checkpoint save/resume |
| `notebooks/03_milestone3_replication.ipynb` | Full run: baseline and extension, 3 seeds each, results next to the paper's, explanation of the difference |
| `slides/` | Final presentation (PowerPoint and PDF) |
| `docs/` | Compute plan and the paper-reading worksheet |

## How to run
Open `notebooks/03_milestone3_replication.ipynb` in Google Colab, choose a **T4 GPU** runtime and **Run all** (about 1 hour; it asks to mount Google Drive for checkpoints).
The notebook downloads the dataset from Hugging Face itself (about 918 MB, MIT license, no login).

## Limitations
- Test set is 50 images (the release holds only 300 distinct images).
- The data contain no velocity-model labels (each image is a different crop), so the validation split is only approximately velocity-model-disjoint.
- I used the gas-affected area as the chimney label, my reading of the paper; I could not confirm it with the authors.
- Batch size (8), epochs (50) and the 0.5 threshold are my choices; the paper does not report them. Only 3 seeds.

## AI use
I used Claude (Anthropic) to help check paper details and to help write and debug code, the notebooks' text cells and the slides. I ran all experiments myself in Google Colab.
