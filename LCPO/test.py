import torch
import numpy as np
from buffer import ReservoirBuffer
from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity

# 定义平均池化函数，用于将 BERT 输出池化成句子向量
def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state  # [batch_size, seq_len, hidden_size]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask

# 使用 BERT 进行编码，返回归一化后的句子嵌入
def bert_encode(sentences, model, tokenizer):
    encoded_input = tokenizer(sentences, padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        model_output = model(**encoded_input)
    embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
    # L2 归一化
    embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
    return embeddings.cpu().numpy()

# 定义一个函数，直接找出 buffer 中与新文本最不相关的句子
def find_least_relevant(buffer_embeddings, new_embeddings):
    """
    buffer_embeddings: 历史文本嵌入矩阵，形状 (N, d)
    new_embeddings: 新文本嵌入矩阵，形状 (M, d)，通常 M=1
    返回：最不相关的样本索引，以及所有的余弦相似度
    """
    # 如果有多个新文本，这里取均值；通常只有一个新句子
    mean_new = np.mean(new_embeddings, axis=0).reshape(1, -1)
    sims = cosine_similarity(buffer_embeddings, mean_new).squeeze()  # 每个 buffer 句子与新文本的相似度
    least_idx = np.argmin(sims)
    return least_idx, sims

# 初始化 BERT 模型和分词器
tokenizer = BertTokenizer.from_pretrained("/usr/gao/gubincheng/article_rep/ENDEF-SIGIR2022/ENDEF-SIGIR2022-main/bert-base-uncased")
model = BertModel.from_pretrained("/usr/gao/gubincheng/article_rep/ENDEF-SIGIR2022/ENDEF-SIGIR2022-main/bert-base-uncased")
model.eval()  # 切换到评估模式

buffer = ReservoirBuffer(buffer_size=5)

# 假设我们初始 buffer 中存储一些策略性文本（通过 BERT 编码后存储）
initial_texts = [
    "Reinforcement learning can be applied to robotics.",
    "Optimization of policies is critical in online environments.",
    "Non-stationary contexts require robust learning methods.",
    "Weather forecasts are essential for agriculture.",
    "The market dynamics change rapidly in economic systems."
]

# 对初始文本进行编码并加入 buffer
embeddings = bert_encode(initial_texts, model, tokenizer)
for text, emb in zip(initial_texts, embeddings):
    sample = {"text": text, "embedding": emb}
    buffer.add(sample)

# 此时 buffer 中已有 5 个样本，下面我们可以模拟添加新样本
new_text = "Design a strategy for efficient online reinforcement learning."
new_embedding = bert_encode([new_text], model, tokenizer)[0]
new_sample = {"text": new_text, "embedding": new_embedding}
buffer.add(new_sample)  # 这可能会替换掉 buffer 中的某个样本

# 获取 buffer 中所有样本的嵌入（同时保留原始文本）
all_samples = buffer.get_all()
buffer_sentences = [sample["text"] for sample in all_samples]
buffer_embeddings = np.stack([sample["embedding"] for sample in all_samples])

# 对新的文本进行 OOD 检测：找出 buffer 中与新文本最不相关的样子
least_idx, sims = find_least_relevant(buffer_embeddings, np.array([new_embedding]))

print("新文本：", new_text)
print("\nBuffer 中所有文本与新文本的余弦相似度：")
for idx, sim in enumerate(sims):
    print(f"{idx}: {buffer_sentences[idx]}  相似度: {sim:.4f}")

print(f"\nBuffer 中最不相关的文本为：{buffer_sentences[least_idx]} (相似度: {sims[least_idx]:.4f})")
