import random
import torch
import torch.nn as nn
import torch.optim as optim
from buffer import ReservoirBuffer
import numpy as np
from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity

#############################################
# 1. Reservoir Buffer + BERT 编码 + OOD 检测
#############################################

# BERT 句子编码部分
def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state  # [batch_size, seq_len, hidden_size]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask

def bert_encode(sentences, model, tokenizer):
    encoded_input = tokenizer(sentences, padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        model_output = model(**encoded_input)
    embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
    embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)  # L2归一化
    return embeddings.cpu().numpy()

def find_least_relevant(buffer_embeddings, new_embeddings):
    """
    buffer_embeddings: (N, d) 的 numpy 数组
    new_embeddings: (M, d) 的 numpy 数组（通常 M=1）
    返回：与新文本余弦相似度最低的样本索引，以及所有相似度
    """
    mean_new = np.mean(new_embeddings, axis=0).reshape(1, -1)
    sims = cosine_similarity(buffer_embeddings, mean_new).squeeze()
    least_idx = np.argmin(sims)
    return least_idx, sims

# 初始化 BERT 模型与分词器
tokenizer = BertTokenizer.from_pretrained("/usr/gao/gubincheng/article_rep/ENDEF-SIGIR2022/ENDEF-SIGIR2022-main/bert-base-uncased")
bert_model = BertModel.from_pretrained("/usr/gao/gubincheng/article_rep/ENDEF-SIGIR2022/ENDEF-SIGIR2022-main/bert-base-uncased")
bert_model.eval()

# 初始化 ReservoirBuffer（容量设为 5）
buffer = ReservoirBuffer(buffer_size=5)

# 将一些初始策略性文本加入 buffer（先用 BERT 编码存储）
initial_texts = [
    "Reinforcement learning can be applied to robotics.",
    "Optimization of policies is critical in online environments.",
    "Non-stationary contexts require robust learning methods.",
    "Weather forecasts are essential for agriculture.",
    "The market dynamics change rapidly in economic systems."
]
embeddings = bert_encode(initial_texts, bert_model, tokenizer)
for text, emb in zip(initial_texts, embeddings):
    sample = {"text": text, "embedding": emb}
    buffer.add(sample)

# 模拟添加一个新文本
new_text = "Design a strategy for efficient online reinforcement learning."
new_embedding = bert_encode([new_text], bert_model, tokenizer)[0]
new_sample = {"text": new_text, "embedding": new_embedding}
buffer.add(new_sample)  # 可能会替换掉 buffer 中的某个样本

# 从 buffer 中找出与新文本最不相关的样本
all_samples = buffer.get_all()
buffer_sentences = [sample["text"] for sample in all_samples]
buffer_embeddings = np.stack([sample["embedding"] for sample in all_samples])
least_idx, sims = find_least_relevant(buffer_embeddings, np.array([new_embedding]))

print("【OOD 检测】")
print("新文本：", new_text)
print("Buffer 中各文本与新文本的余弦相似度：")
for idx, sim in enumerate(sims):
    print(f"{idx}: {buffer_sentences[idx]}  相似度: {sim:.4f}")
print(f"最不相关的文本：{buffer_sentences[least_idx]} (相似度: {sims[least_idx]:.4f})\n")

#############################################
# 2. 约束优化与策略更新模块（示例）
#############################################

# 定义一个简单的策略网络（例如一个两层全连接网络）
class PolicyNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(PolicyNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.softmax = nn.Softmax(dim=-1)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return self.softmax(x)

# 假设策略网络输入维度与 BERT 输出维度一致（例如 768 或者可设为 384，视模型而定）
input_dim = 768   # 若使用 "bert-base-uncased" 原始输出一般为 768
hidden_dim = 128
output_dim = 10   # 假设有 10 个离散动作
policy = PolicyNet(input_dim, hidden_dim, output_dim)

# 辅助函数：将策略参数扁平化
def get_flat_params(model):
    return torch.cat([param.view(-1) for param in model.parameters()]).detach().cpu().numpy()

def set_flat_params(model, flat_params):
    flat_params = torch.tensor(flat_params, dtype=torch.float32)
    pointer = 0
    for param in model.parameters():
        num_param = param.numel()
        new_param = flat_params[pointer:pointer+num_param].view_as(param)
        param.data.copy_(new_param)
        pointer += num_param

# 计算策略梯度损失（这里仅作示例，使用负对数似然损失）
def compute_loss(policy, batch):
    # batch 为字典，包含 'state' 和 'target'（目标动作的索引）
    states = batch['state']  # Tensor，形状 [batch_size, input_dim]
    target_actions = batch['target']  # Tensor，形状 [batch_size]
    output = policy(states)
    log_probs = torch.log(output + 1e-8)
    loss = nn.NLLLoss()(log_probs, target_actions)
    return loss

def compute_gradient(policy, batch):
    loss = compute_loss(policy, batch)
    policy.zero_grad()
    loss.backward()
    grad = []
    for param in policy.parameters():
        grad.append(param.grad.view(-1))
    grad = torch.cat(grad)
    return grad.detach().cpu().numpy()

# 这里用一个简化的方式计算 Fisher 向量积：直接近似为恒等映射（仅为示例）
def compute_fisher_vector_product(policy, ood_batch, p):
    p = torch.tensor(p, dtype=torch.float32)
    return p.numpy()  # identity 映射

# 这里简化 KL 计算，实际中应计算策略输出分布的 KL 散度；示例返回一个较小的常数
def compute_kl(theta_old, theta_new, ood_batch):
    return 1e-3

# 共轭梯度求解函数
def conjugate_gradient(Avp, b, iters=10, residual_tol=1e-10):
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rsold = np.dot(r, r)
    for i in range(iters):
        Ap = Avp(p)
        alpha = rsold / (np.dot(p, Ap) + 1e-8)
        x += alpha * p
        r -= alpha * Ap
        rsnew = np.dot(r, r)
        if np.sqrt(rsnew) < residual_tol:
            break
        p = r + (rsnew / (rsold + 1e-8)) * p
        rsold = rsnew
    return x

def line_search(policy, theta_old, full_step, loss_fn, kl_fn, max_kl, backtrack_ratio=0.8, max_backtracks=10):
    theta_old_np = theta_old.copy()
    loss_old = loss_fn(theta_old_np)
    for i in range(max_backtracks):
        step_frac = backtrack_ratio ** i
        theta_candidate = theta_old_np + step_frac * full_step
        set_flat_params(policy, theta_candidate)
        loss_candidate = loss_fn(theta_candidate)
        kl_candidate = kl_fn(theta_candidate)
        if loss_candidate < loss_old and kl_candidate <= max_kl:
            return theta_candidate
    return theta_old_np

def update_policy(policy, current_batch, ood_batch, max_kl=1e-2):
    theta_old = get_flat_params(policy)
    grad = compute_gradient(policy, current_batch)
    
    def Fvp(p):
        return compute_fisher_vector_product(policy, ood_batch, p) + 1e-3 * p
    step_direction = conjugate_gradient(Fvp, grad, iters=10)
    Fvp_step = Fvp(step_direction)
    step_size = np.sqrt(2 * max_kl / (np.dot(step_direction, Fvp_step) + 1e-8))
    full_step = step_direction * step_size
    
    def loss_fn(theta):
        set_flat_params(policy, theta)
        return compute_loss(policy, current_batch).item()
    
    def kl_fn(theta):
        return compute_kl(theta_old, theta, ood_batch)
    
    theta_new = line_search(policy, theta_old, full_step, loss_fn, kl_fn, max_kl)
    set_flat_params(policy, theta_new)
    return theta_new

# 模拟一个 dummy 当前批次和 OOD 批次（实际中应由环境交互获得）
# 假设状态向量维度与 BERT 输出相同，我们这里随机生成一些数据作为示例
batch_size = 4
# current_batch: 字典包含 'state' 和 'target'
current_batch = {
    "state": torch.randn(batch_size, input_dim),
    "target": torch.randint(0, output_dim, (batch_size,))
}
# ood_batch：同样生成随机数据作为 OOD 样本
ood_batch = {
    "state": torch.randn(batch_size, input_dim),
    "target": torch.randint(0, output_dim, (batch_size,))
}

print("【策略更新前】扁平参数长度：", len(get_flat_params(policy)))
# 更新策略
new_theta = update_policy(policy, current_batch, ood_batch, max_kl=1e-2)
print("【策略更新后】扁平参数长度：", len(new_theta))
