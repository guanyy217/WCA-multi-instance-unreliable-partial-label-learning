"""User-supplied IO functions, extracted unchanged from sections 3-7.
Source SHA-256 a0ef7c16a795c97b2a56f185ca22c9ef4f5f31cfef7e55505a2ea44854df4edd.
The split generator and single-fold demonstration are deliberately not run.
"""
import numpy as np
import torch
import scipy.io as sio
from pathlib import Path
from torch.nn.utils.rnn import pad_sequence

# 3. 读取官方MIPL数据集
# ============================================================

def load_mipl_data(data_path):

    raw = sio.loadmat(data_path, variable_names=["data"])
    data = raw["data"]

    bags = []

    for i in range(len(data)):

        # 第一列为每个包包含的实例特征
        bag = np.asarray(data[i, 0], dtype=np.float32)

        # 检查数据有效性
        if bag.ndim != 2 or len(bag) == 0:
            raise ValueError("Invalid bag data")

        if not np.isfinite(bag).all():
            raise ValueError("Invalid feature values")

        bags.append(np.ascontiguousarray(bag))

    return bags


# ============================================================
# 4. 读取预先生成的训练集和测试集划分
# ============================================================

def load_fold_indices(index_path, num_bags):

    index_data = sio.loadmat(index_path)

    # MATLAB索引从1开始，Python索引从0开始
    train_ids = np.asarray(
        index_data["trainIndex"],
        dtype=np.int64
    ).reshape(-1) - 1

    test_ids = np.asarray(
        index_data["testIndex"],
        dtype=np.int64
    ).reshape(-1) - 1

    # 检查训练集和测试集是否重叠
    if np.intersect1d(train_ids, test_ids).size > 0:
        raise ValueError("Train and test sets overlap")

    # 检查是否覆盖全部包，且无重复索引
    all_ids = np.concatenate([train_ids, test_ids])

    if not np.array_equal(
        np.sort(all_ids), np.arange(num_bags)
    ):
        raise ValueError("Invalid dataset split")

    return train_ids, test_ids


# ============================================================
# 5. 读取MIUPLL不可靠候选标签
# ============================================================

def load_candidate_labels(candidate_path, train_ids):

    candidate_data = sio.loadmat(
        candidate_path,
        variable_names=[
            "sourceBagIndex",
            "observedCandidateMask"
        ]
    )

    # 获取候选标签对应的原始包索引
    bag_ids = np.asarray(
        candidate_data["sourceBagIndex"],
        dtype=np.int64
    ).reshape(-1) - 1

    # 获取观测候选标签矩阵
    candidate_labels = np.asarray(
        candidate_data["observedCandidateMask"],
        dtype=np.uint8
    )

    # 检查候选标签和训练包是否一一对应
    if not np.array_equal(bag_ids, train_ids):
        raise ValueError("Candidate labels are not aligned")

    if candidate_labels.shape[0] != len(train_ids):
        raise ValueError("Invalid candidate matrix")

    if not np.isin(candidate_labels, [0, 1]).all():
        raise ValueError("Invalid candidate values")

    if np.any(candidate_labels.sum(axis=1) == 0):
        raise ValueError("Empty candidate set")

    return candidate_labels


# ============================================================
# 6. 数据预处理
# ============================================================

def preprocess_data(bags, train_ids, normalize=False):

    # 统一数据类型
    bags = [
        np.ascontiguousarray(bag, dtype=np.float32)
        for bag in bags
    ]

    # 可选：Z-score标准化
    if normalize:

        # 仅使用训练集实例计算均值和标准差
        train_features = np.concatenate(
            [bags[i] for i in train_ids],
            axis=0
        )

        mean = train_features.mean(
            axis=0, dtype=np.float64
        )

        std = train_features.std(
            axis=0, dtype=np.float64
        )

        std = np.where(std == 0, 1.0, std)

        # 对全部数据应用相同的标准化参数
        bags = [
            ((bag - mean) / std).astype(np.float32)
            for bag in bags
        ]

    # 转换为PyTorch张量
    bags = [
        torch.from_numpy(bag)
        for bag in bags
    ]

    return bags


# ============================================================
# 7. 处理不同包的实例数量不一致问题
# ============================================================

def pad_bags(bags):

    # 获取每个包的真实实例数量
    lengths = torch.tensor(
        [len(bag) for bag in bags],
        dtype=torch.long
    )

    # 对不同长度的包进行零填充
    padded_bags = pad_sequence(
        bags,
        batch_first=True,
        padding_value=0.0
    )

    # 创建有效实例掩码
    max_len = padded_bags.shape[1]

    mask = (
        torch.arange(max_len).unsqueeze(0)
        < lengths.unsqueeze(1)
    )

    return padded_bags, mask
