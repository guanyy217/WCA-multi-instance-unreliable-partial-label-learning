# WCA 论文图 1 至图 3 的复现

这套程序从 8 条真实样本记录、人工标注统计和参数实验的逐次正确包数重绘三张图。运行时不调用训练程序、图像生成模型、远端接口或整图截图。

## 运行

实测环境为 Python 3.13.9、Matplotlib 3.11.0、NumPy 2.5.0、Pillow 12.3.0、PyMuPDF 1.28.2。建议使用独立 Python 环境。依赖安装完成后可离线运行。无需 GPU 或 LaTeX。

```bash
python -m pip install -r requirements.txt
python reproduce.py --out ./plots
```

默认使用 Matplotlib 自带的 STIXGeneral。图 1、图 2 的照片位置显示带样本编号的矢量卡片，分块边界表示实例划分。编号是原始图像的零起始行号，颜色没有类别含义。图 3 的数值和图例与论文一致。程序向指定输出目录写入以下 11 份文件。

|文件|内容|
|---|---|
|`exchange.pdf`、`exchange.png`、`exchange.svg`|图 1 的 MIPL、UPLL、MIUPLL 对照|
|`selection.pdf`、`selection.png`、`selection.svg`|图 2 的两种预测、逐包扣分和选模流程|
|`parameter_study.pdf`、`parameter_study.png`、`parameter_study.svg`|图 3 的六个参数子图|
|`points.csv`|每个绘图位置的横坐标、实际参数、十次正确包数、准确率和总体标准差|
|`checks.json`|图像模式、标注检查、候选集合、示例得分和参数统计|

PDF 用于论文排版，PNG 便于直接查看，SVG 保留文本和矢量形状。不要使用 Python 的 `-O` 模式，程序中的断言会检查数据和坐标。

## 用手头的论文 PDF 离线重画

打开学生资料包中的 `figures` 文件夹，在这里运行命令。程序从上一级的本地论文中取出 8 个样本在图 1 和图 2 中的 17 处缩略照片。两图中同一照片可能按不同尺寸展示。无需为这一步另下训练集。只拿到 GitHub 代码时，请将路径改为本人有权使用且包含对应插图的论文 PDF。

~~~bash
python reproduce.py --out paper --photo-pdf ../论文.pdf --original-font
~~~

没有 Times New Roman 时去掉 `--original-font`。如果 PDF 经过压缩或照片有变化，程序会停止并提示改用原稿或官方数据。照片缩略图保留排版时的采样，重新裁切原图时请使用下节的方法。

`data/photo_boxes.csv` 记录每处样本的编号、版面位置、像素尺寸、像素对齐偏移和 RGB 摘要。透明的分块间隙另有透明度摘要。程序只读取与摘要匹配的照片资源，所有文字、图框、连线、候选集和曲线均用代码重新绘制。不会用论文截图生成新图，也不会联网。图 3 只读取数值记录。

## 用原始照片重绘

图 1、图 2 取自真实 CIFAR-10 动物图像。引言的组织图像是用来说明一张图如何分成多个实例的例子。图内没有组织切片。图片没有随脚本提供。

从 [CIFAR-10 原始发布页](https://www.cs.toronto.edu/~kriz/cifar.html) 的 **CIFAR-10 python version** 获取有权使用的原始压缩包，保留原文件名和内容。从 [CIFAR-10N 发布仓库](https://github.com/UCSC-REAL/cifar-10-100n) 的 [data 目录](https://github.com/UCSC-REAL/cifar-10-100n/tree/main/data) 获取 `CIFAR-10_human.pt` 可选做全库核对。两份输入都只从本地读取。示例假定它们位于工作目录旁的 `inputs` 文件夹。

```bash
python reproduce.py --out ../local-plots --photos ../inputs/cifar-10-python.tar.gz --annotations ../inputs/CIFAR-10_human.pt
```

`--photos` 会把编号卡片换为校验过的原图，`--annotations` 会重新核对 8 条记录和 50,000 条训练图的统计。两个选项可分开使用。若本机已合法安装 Times New Roman，可额外传入 `--original-font` 恢复论文所用字体。未安装时去掉该选项。照片模式导出的 PDF、SVG、PNG 含原始像素，应当保留在有权使用这些照片的本地目录。

程序只接受与原始文件 SHA-256 一致的可选输入。它按字节读取指定数组，不执行 pickle 文件中的指令，也不将归档展开到磁盘。

|输入|SHA-256|
|---|---|
|`cifar-10-python.tar.gz`|`6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`|
|`CIFAR-10_human.pt`|`873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310`|

## 图 1 的样本和候选集

`data/examples.csv` 的 `index` 是 CIFAR-10 Python 训练批按顺序连接后的行号，首行从 0 计数。批号为 `index // 10000 + 1`，批内行号为 `index % 10000`。`reference` 是参考类别，`response1` 至 `response3` 对应三列人工回答。把回答去重、按英文名称排序，得到图中的候选集。`sha256_rgb` 是 32 × 32 × 3、uint8、RGB 通道顺序的原始像素摘要，不是 PNG 文件摘要。

|行号|参考类|去重候选|图中的用途|
|---:|---|---|---|
|543|deer|deer、horse|图 1 左边的包，图 2 的留出包|
|18476|deer|dog、horse|图 1 右边的样本，图 2 的一个参照包|
|7、91、431|horse、cat、dog|各行见 CSV|图 2(a) 叠放的三个训练包|
|575、40|horse、dog|cat、horse 和 cat、dog|图 2(b) 另外两个参照包|
|363|deer|deer、dog|图 2(c) 示意的新包，预测时不显示候选|

同一张照片可作为单个实例，也可切成 2 × 2 的四块表示一个包。原始人工回答针对整张照片，不给每一块单独赋予类别。图 1 上排对照输入单位和真类是否保证在候选中，下排对照整包真类出现与遗漏两种情形。

`data/response_totals.csv` 按去重后的回答数 `candidate_count` 分组。`images` 是组内图片数，`missing` 是无人答中参考类的图片数。只合并至少有两个不同回答的组，得到 (493 + 292) / (16,781 + 3,041) = 785 / 19,822，约 3.96%。这项统计用于引言，不是图 3 的实验遗漏率。

## 图 2 的计算和绘制

`diagrams.py` 内的坐标单位为 PDF 点，原点在左上，向右、向下递增。可修改 `sheet` 的尺寸、`face` 和 `label` 的位置、`arr` 的折点、`graph` 的邻接示意、`network` 的层间连线和 `index_card` 的编号布局。颜色取自文件顶部的 Matplotlib 色盘。照片模式通过 `example` 和 `bag` 读入真实像素。SVG 中的正文可单独编辑。

(a) 同一个留出包由图模型和实例编码器分别预测。图中的分支、节点、柱高、示例预测 deer 和 horse、所画折分及新包预测仅说明算法计算过程，不是模型训练记录。真实观测部分是照片索引、参考类别和人工候选。

(b) 固定留出包 543 和参照包 18476、575、40。四个候选集都含两个类别。计算预测是否命中本包，再减去该预测在另外三个包候选中的出现比例。鹿得 1 − 0/3 = 1，马得 1 − 2/3 = 1/3。代码从 CSV 推出命中和计数，用分数运算生成标注。修改 `pred` 或 `ks` 设计自己的例子时，应同时修改针对论文原例的检查和文字说明。

(c) 四折轮换后按原序把每个包的分数相加。A、C 使用覆盖率，B、D 使用 WCA。上支 A、B 直接取首个最高分配置，下支 C、D 在式（9）的容差内依次优先图模型、较短路径和较早序号。两支各自重拟合选出的配置。修改分支文字、线条和箭头可从 diagrams.py 的 “First maximum” 和 “Within tolerance” 定位。图 1 只有两个包时，恒预测鹿和恒预测马的 WCA 总分都是零。图 2(b) 换了参照组，给出的是一个包的分数。

## 图 3 的原始计数和统计

图 3 来自早期独立的图模型单因素扫描。正文表 1 至表 3 使用另一批统一的 380 个配置，配置选择只读取训练折的候选和预测。该图不表示 380 个配置的测试曲线，也没有把主表选出的配置固定为图中的参考点。

`data/sensitivity_splits.csv` 每行记录一套已完成的实验划分。每个设置恰有十行。以 `series, rho, k, T, D` 为键分组，计数保持整数，不需要从曲线反推。

|字段|含义|
|---|---|
|`series`|`r1`、`r2`、`r3` 分别为 MNIST 三种候选设置，`CRC-SIFT` 为组织图像的 SIFT 表示|
|`rho`|训练集真类遗漏率，0.0 和 0.4|
|`k`、`T`、`D`|基础近邻数、池化温度、传播层数|
|`split`|预存分层划分编号，1 至 10|
|`correct`、`test_bags`|预测正确的测试包数和测试包总数。MNIST 每次 150 包，CRC-SIFT 每次 2,100 包|
|`source`|原始归档来源。compact 为完整图参数扫描，evaluation 为封存评测，crc_extra 为 CRC-SIFT 三个补齐点。加号表示两个来源的十次计数均相同，仅计一次|

`sensitivity.py` 以 (k, T, D) = (64, 1, 2) 为参考，每列只改变一个参数。上排 (a)–(c) 没有遗漏，下排 (d)–(f) 遗漏 40%。两行的横坐标相同。近邻数取 2、16、32、64，温度取 0.25、0.5、1、2，深度取 1、2、3、4、5。横坐标使用等间距的离散位置，刻度文字给出实际取值。

每组十次测试包数相等，准确率百分数为 `100 × sum(correct) / (10 × test_bags)`。程序还逐次计算百分数并给出十次的总体标准差。参考设置在三个子图重复出现，因此 4 条曲线 × 2 种遗漏率 × (4 + 4 + 5) 得到 104 个绘图位置，去重后是 88 个设置、880 条划分记录。这组曲线用于参数敏感性分析，不能据测试峰值回选主表参数。

图内的四个标注由 sensitivity.py 计算。用同一条曲线最右端的未舍入均值减最左端，再以百分点显示。图 (b) 的 r3、SIFT 分别为 −12.40 和 +7.13，图 (c)、(f) 的 r3 分别为 +26.80 和 +2.73。两行各三张等宽子图共用图例。近邻数 k 是四个离散档位，等距显示不代表间距相等。线型与点型用于灰度辨识，近重合段可以查看 points.csv 中的十次计数。

## 数据来源与许可

CIFAR-10 由 Alex Krizhevsky、Vinod Nair 和 Geoffrey Hinton 发布。原始发布页给出训练批格式和下载入口，未据此确认所选照片可随代码公开再分发。本目录不包含图像像素或系统字体。[CIFAR-10 发布说明](https://www.cs.toronto.edu/~kriz/cifar.html)

人工回答来自 UCSC-REAL 的 CIFAR-10N，相关论文为 *Learning with Noisy Labels Revisited: A Study Using Real-World Human Annotations*，ICLR 2022。这里选取 8 条记录，将类别编号换成英文名称，并汇总全训练集的回答数和遗漏数。相关标注数据按原项目的 CC BY-NC 4.0 使用，保留来源、署名与修改说明，限非商业用途。这项许可不自动扩展到 CIFAR-10 原始照片。[数据仓库](https://github.com/UCSC-REAL/cifar-10-100n) · [项目许可](https://github.com/UCSC-REAL/cifar-10-100n/blob/main/LICENSE.md) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

参数实验只含本研究已归档的测试包汇总计数，不含影像、患者信息、逐包特征、真实类别或模型权重。
