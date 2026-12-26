# WCA · Multi-Instance Unreliable Partial-Label Learning

**[学生交接说明 · 全文重写、逐图重画和实验复核](HANDOFF.md)**

## Reproduce the figures

[绘图代码、数据和中文说明](figures/README.md) · [Plotting inputs and Python scripts](figures/)

Use a separate Python environment for the plotting dependencies. From the repository root, run

~~~bash
python -m pip install -r figures/requirements.txt
python figures/reproduce.py --out plots
~~~

For the original photographs, see the local input options in the figure guide. The default offline example uses editable diagrams in their place.


Source for *Can Unreliable Candidate Labels Rank Multi-Instance Classifiers?* The implementation includes width-adjusted candidate agreement, the graph learner, the candidate-supervised encoder, and four-fold model selection.

## Reproduce Figure 3

The MNIST-MIPL r3 example contains 500 bags in five classes. These three settings show the zero-omission curve in Figure 3(a–b). Each uses the ten original 350/150 stratified splits.

| Setting | Accuracy (%) |
| --- | ---: |
| k=16, T=1, D=2 | 94.53 |
| k=64, T=0.25, D=2 | 88.20 |
| k=64, T=2, D=2 | 75.80 |

The 30 split results were verified locally with Windows x64, Python 3.9.25, PyTorch 2.0.1+cu118, and an RTX 4090 Laptop GPU.

```powershell
python -m pip install torch==2.0.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
$env:PYTHONHASHSEED = '0'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:OPENBLAS_NUM_THREADS = '1'
curl.exe --location --fail --output MNIST_MIPL_r3.mat https://raw.githubusercontent.com/tangw-seu/MIPLMA/774fe21cad5327e7b1e2e19c8ba76f8f2660fcfa/data/MNIST_MIPL/MNIST_MIPL_r3.mat
python prepare_data.py MNIST_MIPL_r3.mat
python reproduce.py
```

The download selects the author's r3 MAT file. The data preparation command also accepts the author's MNIST-MIPL ZIP. It verifies the source file, splits, and candidate sets, then separates scoring labels from inputs. The runner saves predictions before loading scoring labels and checks the correct count on each split. Use `--fold 1` for the first split or `--out` to save a new run. Figure 3 is verified with the default CUDA device. See [data source and terms](DATA.md).

For model selection on your own data, give `wca.fit_predict` the training bags, observed candidate sets, query bags, and an ordered grid. The MNIST grid in `wca.paper_grid` uses k=4 or 12, T=0.25 or 0.5, and propagation depths 2, 4, or 6. The associated encoder uses T=1, 80 epochs, β=0.5, AdamW learning rate 0.001, and weight decay 0.0001.
