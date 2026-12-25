# Data source

CRC-MIPL-SIFT is the SIFT representation of the colorectal tissue dataset introduced by Wei Tang, Weijia Zhang and Min-Ling Zhang in *Disambiguated Attention Embedding for Multi-Instance Partial-Label Learning* (NeurIPS 2023). [Original paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b1917a4bcfab403c3cdd6c6bbaf9fda0-Abstract-Conference.html) · [Academic-use data and terms](https://palm.seu.edu.cn/zhangml/Resources.htm)

The author-hosted file supplies the 7,000 bags and original candidate sets. At zero omission those candidate sets match the archive. The study's own ten stratified 70/30 splits are listed as test IDs in `data/test_splits.json`. The setup script preserves the original bag order and separates truth labels for scoring. The authors provide the dataset for academic use. The MIT license covers the WCA source files. Download the data under the original terms.
