# WCA · Multi-Instance Unreliable Partial-Label Learning

Code for *Can Unreliable Candidate Labels Rank Multi-Instance Classifiers?*

WCA ranks models by subtracting the chance agreement with candidate labels on other bags of the same candidate-set width. This repository includes the graph learner, candidate-supervised encoder, four-fold training-side model selection, and refitting of the selected configuration. True test labels enter the scorer after predictions have been saved.

## CRC-SIFT example

The example is the zero-omission CRC-SIFT condition using the manuscript's ten original 70/30 splits. Download [CRC-MIPL-SIFT.zip](https://palm.seu.edu.cn/zhangml/files/CRC-MIPL-SIFT.zip) from the [authors' academic resources](https://palm.seu.edu.cn/zhangml/Resources.htm). The repository supplies the experimental split IDs, source hashes, and reference scores. The input preparation command validates the author's file and all ten training, test, and observed-candidate hashes.

The recorded environment is Linux, an NVIDIA CUDA GPU, PyTorch 2.8.0+cu128, NumPy 2.2.6, and SciPy 1.15.3.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python prepare_data.py CRC-MIPL-SIFT.zip
PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 python reproduce.py
PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 python reproduce_full.py
```

Both experiment commands accept `--fold 1` for the first outer split, and `--out` for a fresh output directory. `reproduce.py` runs the three fixed graph configurations from Figure 3. `reproduce_full.py` searches the full CRC grid on inner folds, refits on the outer training split, and compares each selection and test count with the archived reference.

## Candidate grid and reference results

| Component | Candidate settings |
| --- | --- |
| Graph | Neighborhood sizes 16, 32, and 64, temperature 1, propagation depths 1, 2, 4, and 6 |
| Encoder | Temperature 1, 80 epochs, β=0.5, AdamW learning rate 0.001, weight decay 0.0001 |

The archived full selection chose `encoder_T1_E80` on all ten CRC-SIFT splits, with mean accuracy 59.46%. [Archived selections and counts](data/selection_reference.json)

| Fixed graph setting | Figure 3 accuracy (%) |
| --- | ---: |
| k=2, T=1, D=2 | 43.19 |
| k=64, T=0.25, D=2 | 39.02 |
| k=64, T=2, D=2 | 46.15 |

The Figure 3 values were computed on the original AutoDL run and verified against its transferred output. The prepared inputs were checked against the archived experiment. The standalone model-selection entry point has archived reference values and is included for independent rerunning. [Figure 3 fold results](data/expected.csv)

For your own data, use `wca.fit_predict` with training bags, binary observed candidate sets, query bags, and an ordered grid. `wca.paper_grid` defines the recorded search grids. Set `extended_encoder_rates=True` only when the protocol calls for the extended encoder grid. See [data citation and terms](DATA.md).
