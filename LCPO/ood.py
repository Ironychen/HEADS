import numpy as np

def ood_detection_l2(buffer_contexts, current_contexts, sigma):
    """
    buffer_contexts: 历史样本中提取的 context 数组，形状 (N, d)
    current_contexts: 当前批次的 context 数组，形状 (M, d)
    sigma: L2 距离阈值
    返回：被认为是 OOD 的样本索引列表
    """
    # 计算当前批次上下文的均值
    mean_current = np.mean(current_contexts, axis=0)
    # 计算每个历史样本的 L2 距离
    distances = np.linalg.norm(buffer_contexts - mean_current, axis=1)
    # 返回距离超过 sigma 的样本索引
    ood_indices = np.where(distances > sigma)[0]
    return ood_indices

def ood_detection_mahalanobis(buffer_contexts, current_contexts, sigma):
    """
    buffer_contexts: 历史样本中提取的 context 数组，形状 (N, d)
    current_contexts: 当前批次的 context 数组，形状 (M, d)
    sigma: Mahalanobis 距离阈值
    返回：被认为是 OOD 的样本索引列表
    """
    # 计算当前批次上下文的均值和协方差
    mean_current = np.mean(current_contexts, axis=0)
    cov = np.cov(current_contexts, rowvar=False)
    # 为了数值稳定性，可能需要加上一个小的正则项
    cov += 1e-6 * np.eye(cov.shape[0])
    inv_cov = np.linalg.inv(cov)
    # 计算每个历史样本的 Mahalanobis 距离
    diff = buffer_contexts - mean_current
    # 距离计算公式：sqrt(diff.T * inv_cov * diff)
    distances = np.sqrt(np.sum(diff @ inv_cov * diff, axis=1))
    ood_indices = np.where(distances > sigma)[0]
    return ood_indices

# 示例用法：
# 假设历史缓冲中有 100 个上下文样本，每个上下文维度为 3
buffer_contexts = np.random.randn(100, 3)
# 当前批次 20 个样本
current_contexts = np.random.randn(20, 3)
sigma_l2 = 1.0
ood_idx_l2 = ood_detection_l2(buffer_contexts, current_contexts, sigma_l2)
print("L2 OOD indices:", ood_idx_l2)

sigma_mhd = 2.5
ood_idx_mhd = ood_detection_mahalanobis(buffer_contexts, current_contexts, sigma_mhd)
print("Mahalanobis OOD indices:", ood_idx_mhd)
