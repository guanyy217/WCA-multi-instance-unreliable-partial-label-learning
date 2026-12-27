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


Source for *Can Unreliable Candidate Labels Guide Multi-Instance Model Selection?* The implementation includes width-adjusted candidate agreement, the graph learner, the candidate-supervised encoder, and four-fold model selection.

## Use the 380 configurations in the main tables

Use `wca.paper_grid()` without a dataset name. The first 360 settings are graphs in the nested order k, temperature, depth. The last 20 are five encoder learning rates with four checkpoints per rate. The checkpoints at epochs 20, 40, 60 and 80 share a training trajectory within each fold.

| Rule | Returned key | Score | Selection |
|---|---|---|---|
| A | `coverage` | Candidate hit | First maximum |
| B | `centered` | Width-adjusted agreement | First maximum |
| C | `path` | Candidate hit | Path preference within the paired tolerance |
| D | `full` | Width-adjusted agreement | Path preference within the paired tolerance |

Each bag is an array of instances by features. Supply the binary candidate matrix in training-bag order. Keep evaluation labels outside this call. Use `normalize=False` for raw MNIST or FMNIST pixels and `True` for the study's vector inputs. Each training fold needs more than 256 reference bags after excluding the bag itself.

```python
import wca

settings = wca.paper_grid()
runs = wca.fit_predict_all(
    train_bags, candidate_matrix, query_bags, settings,
    normalize=False, device="cuda",
)
predicted_classes, details = runs["full"]
print(details["leader"], details["selected"])
```

This call uses one set of four-fold validation predictions, then refits each distinct selection once. To run rule D alone, use `wca.fit_predict` with the same arguments. If you already have the validation predictions, call `wca.select_oof(predictions, candidate_matrix, settings)`. Supply one row per configuration and one column per training bag, with zero-based predicted class indices in the original bag order. Use `wca.validation_folds(n)` to obtain the four validation blocks. Center scores within each block and candidate width. Singleton groups contribute zero to B and D.

Run `python -m unittest -v test_selection` to check the grid order, score definition, tie handling, checkpoint reuse and graph refit on synthetic inputs. The selector was also checked locally against 800 archived validation runs. It recovered the 3,200 original choices. This repository does not contain the full validation archive or all training datasets. The example below verifies three graph settings from a separate diagnostic.

For the earlier family-specific search, `wca.paper_grid("MNIST")` still gives 12 graphs and one encoder. Setting `extended_encoder_rates=True` adds two more encoder settings to that earlier search.

## Check train/test instance overlap

The paper splits bags. Distinct bags can still contain identical instance vectors. Section 4.2 reports a post hoc scoring check. Run it from the repository root with the standard library alone.

~~~bash
python check_overlap.py
~~~

The [overlap counts](data/instance_overlap.csv) count a bag once per split, without multiplying by the number of candidate widths or omission rates. An instance is seen if its unstandardized feature row exactly matches any row in a training bag in that split. The same-bag count also requires the same multiset of rows. Each of the four CRC views is listed separately.

- All vectors in 1,135 of 3,900 Birdsong test-bag occurrences appear in the corresponding training split. No entire Birdsong bag has a matching multiset.
- In SIVAL one pair of bags with identical features crosses the train/test boundary in three of ten splits. These account for 3 of 4,500 test-bag occurrences.
- [Paired correct counts](data/retained_scores.csv) give the denominator and correct predictions for rules A and D before and after excluding test bags with no unseen vector. For each condition and split, divide the correct-count difference by its own denominator. Average over the 80 conditions and then the ten split indices. The overall D minus A gap goes from −1.086 to −1.161 percentage points. Predictions, selected configurations and training sets stay fixed. Partial overlap remains.

After preparing the MNIST example below, run `python check_overlap.py --mnist` to check all ten MNIST-MIPL r3 splits directly from the instance vectors. The counts for other sources are aggregates. The repository does not redistribute their feature files or individual evaluation labels.

## Reproduce three points from Figure 3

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

## CPU and CUDA comparisons for Figure 3

The reference counts in `reproduce.py` use the CUDA setup above. The program keeps that strict check even with `--device cpu`. On our Windows test host the CPU produced 94.47%, 88.07% and 75.73% in the order shown in the table. Twenty of the thirty split-level correct counts differed from the CUDA references. A difference is reported as a failed check. Keep the output `scores.csv` for inspection.

To inspect why, run this after preparing the features on a host with both devices.

~~~bash
python compare_neighbors.py --fold 1
python compare_neighbors.py
~~~

In our ten-split comparison, 31 of 4,500 predicted classes changed across devices. Keeping the neighbor lists fixed while changing the propagation device changed zero predictions. Changing the neighbor lists with propagation fixed reproduced all 31 differences. The ranking step includes feature computation, distance calculation and nearest-neighbor selection. This check does not distinguish their individual effects. It uses only the three graph settings above. Counts can differ on other systems.
