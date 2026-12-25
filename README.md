# WCA · Multi-Instance Unreliable Partial-Label Learning

Code for *Can Unreliable Candidate Labels Rank Multi-Instance Classifiers?*

## Reproduce Figure 3 with CRC-SIFT

This example uses one dataset, CRC-SIFT, at zero omission. It uses the ten original 70/30 splits. All 30 fold scores and prediction vectors were reproduced on a local Windows x64 computer with Python 3.9.25, PyTorch 2.0.1+cu118, and an NVIDIA RTX 4090 Laptop GPU.

| Configuration | Figure 3 mean accuracy (%) |
| --- | ---: |
| k=2, T=1, D=2 | 43.19 |
| k=64, T=0.25, D=2 | 39.02 |
| k=64, T=2, D=2 | 46.15 |

Run in the verified environment from the repository root.

```powershell
python -m pip install torch==2.0.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
$env:PYTHONHASHSEED = '0'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:OPENBLAS_NUM_THREADS = '1'
curl.exe --location --fail --output CRC-MIPL-SIFT.zip https://palm.seu.edu.cn/zhangml/files/CRC-MIPL-SIFT.zip
python prepare_data.py CRC-MIPL-SIFT.zip
python reproduce.py
```

The example uses the [author-hosted archive](https://palm.seu.edu.cn/zhangml/files/CRC-MIPL-SIFT.zip) for academic use. If you already have the ZIP, proceed directly to `prepare_data.py`. The setup script checks the source hash and frozen inputs. See [data citation and terms](DATA.md). The fit reads features and candidate labels. The scorer opens the held-out labels after all predictions are on disk.

Use `--fold 1` to run the first split, or `--out` to set a fresh output directory. The script checks the three accuracy counts per split before reporting success. [Paper reference counts](data/expected.csv) · [Local verification](data/local_figure3_verification.csv)

## Learner and model-selection source

The release also includes the graph learner, candidate-supervised encoder, width-adjusted candidate agreement, and four-fold training-side selection in `wca.py`. Use `wca.fit_predict` with training bags, observed candidate sets, query bags, and an ordered grid. `wca.paper_grid` records the candidate settings by dataset. On CRC-SIFT the graph grid uses k=16, 32, 64, T=1, and depths 1, 2, 4, 6. The encoder uses T=1, 80 epochs, β=0.5, AdamW learning rate 0.001, and weight decay 0.0001.

`reproduce_full.py` is the independent model-selection and refitting entry point. Its archived selection is `encoder_T1_E80` on all ten splits, with mean accuracy 59.46%. In a local check with the archived PyTorch 2.11.0+cu128 libraries, the first split selected the same encoder and produced 1,246 correct predictions versus 1,235 in the archive. The locally verified paper example is the Figure 3 entry point above. [Archived selections](data/selection_reference.json)
