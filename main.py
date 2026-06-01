import jieba
import numpy as np
from sentence_transformers import CrossEncoder
from transformers import AutoModel, AutoTokenizer
from rank_bm25 import BM25Okapi
import torch
import re

# 方法说明：基于 Hybrid RAG (BM25 + Dense Retrieval + Cross-Encoder Rerank) 的中文问答系统
# 1. BM25: 稀疏检索，擅长精确关键词匹配
# 2. Dense Retrieval: text2vec-base-chinese 语义检索（使用 AutoModel 手动实现编码）
# 3. Cross-Encoder Rerank: bge-reranker-base 精排

# 智能文本切分
def load_doc():
    with open("college_doc.txt", "r", encoding="utf-8") as f:
        content = f.read()
    
    raw_paragraphs = [p.strip() for p in re.split(r'\n\s*\n', content) if len(p.strip()) > 10]
    
    chunks = []
    for para in raw_paragraphs:
        sentences = re.split(r'[。！？\n]', para)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
        
        if len(sentences) <= 2:
            chunks.append(para)
        else:
            window_size = 3
            for i in range(len(sentences) - window_size + 1):
                chunk = "。".join(sentences[i:i+window_size]) + "。"
                chunks.append(chunk)
            if len(sentences) < window_size:
                chunks.append("。".join(sentences) + "。")
    
    return list(dict.fromkeys(chunks))

chunks = load_doc()

# 加载模型
def load_models():
    # 手动加载 text2vec（使用 AutoModel 绕过 SentenceTransformer 的路径解析 bug）
    tokenizer = AutoTokenizer.from_pretrained(r".\text2vec-base-chinese")
    model = AutoModel.from_pretrained(r".\text2vec-base-chinese")
    
    # CrossEncoder 重排序（本地路径正常加载）
    reranker = CrossEncoder(r".\bge-reranker-base")
    
    # BM25
    tokenized_chunks = [list(jieba.cut(chunk)) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    
    return tokenizer, model, reranker, bm25, tokenized_chunks

# 加载模型
print("正在加载模型，请稍候...")
tokenizer, model, reranker, bm25, tokenized_chunks = load_models()
print("模型加载完成！")

# 手动编码函数（替代 SentenceTransformer.encode）
def encode_texts(texts):
    if isinstance(texts, str):
        texts = [texts]
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        outputs = model(** inputs)
    # Mean pooling
    attention_mask = inputs['attention_mask']
    token_embeddings = outputs.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).float()
    sum_embeddings = (token_embeddings * input_mask_expanded).sum(dim=1)
    return sum_embeddings / input_mask_expanded.sum(dim=1).clamp(min=1e-9)

# 预编码所有 chunk
def encode_chunks():
    embeddings = []
    batch_size = 32
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        emb = encode_texts(batch)
        embeddings.append(emb)
    return torch.cat(embeddings, dim=0)

# 编码 chunks
print("正在预编码文档片段...")
chunk_embeddings = encode_chunks()
print("文档编码完成！")

# Hybrid 检索
def hybrid_retrieve(question, top_k=10):
    # BM25 检索
    tokenized_q = list(jieba.cut(question))
    bm25_scores = bm25.get_scores(tokenized_q)
    bm25_indices = np.argsort(bm25_scores)[-min(top_k*2, len(chunks)):][::-1]
    
    # 向量检索
    q_emb = encode_texts(question)
    dense_scores = torch.cosine_similarity(q_emb, chunk_embeddings).cpu().numpy()
    dense_indices = np.argsort(dense_scores)[-min(top_k*2, len(chunks)):][::-1]
    
    # 融合
    candidate_indices = list(set(bm25_indices.tolist() + dense_indices.tolist()))
    candidates = [chunks[i] for i in candidate_indices]
    
    # Cross-Encoder 重排序
    if len(candidates) > 1:
        pairs = [[question, c] for c in candidates]
        rerank_scores = reranker.predict(pairs)
        ranked_indices = np.argsort(rerank_scores)[::-1]
        candidates = [candidates[i] for i in ranked_indices]
    
    return candidates[:top_k]

# 提取和问题最相关的1句话
def extract_relevant_sentences(question, context, max_sentences):

    # 把段落拆分成单个句子
    sentences = re.split(r'[。！？]', context)
    sentences = [s.strip() + "。" for s in sentences if len(s.strip()) > 5]
    
    # 如果只有1句话，直接返回
    if len(sentences) <= max_sentences:
        return "".join(sentences)
    
    # 用CrossEncoder计算每个句子和问题的相关性得分
    pairs = [[question, s] for s in sentences]
    scores = reranker.predict(pairs)
    
    # 取得分最高的前N句话
    top_indices = np.argsort(scores)[-max_sentences:][::-1]
    top_sentences = [sentences[i] for i in top_indices]
    
    # 按原文顺序拼接（避免语序混乱）
    top_sentences_sorted = sorted(top_sentences, key=lambda x: context.find(x))
    return "".join(top_sentences_sorted)


def get_ai_answer(question):
    results = hybrid_retrieve(question, top_k=3)
    if not results:
        return "未找到相关资料。"
    
    # 第一步：取最相关的段落
    main_context = results[0]
    # 第二步：从段落里提取1-2句核心答案
    main_answer = extract_relevant_sentences(question, main_context, max_sentences=1)
    
    #response = f"📌 根据学院资料：\n\n{main_answer}"
    response = f"{main_answer}"

    return response

# 测试样例执行函数
def run_test_cases():
    required_questions = [
        "中山大学人工智能学院是哪一年成立的？",
        "中山大学人工智能学院三大研究方向是什么？",
        "中山大学人工智能学院现有教职工有多少？",
        "中山大学人工智能学院育人理念是什么？",
        "中山大学人工智能学院牵头建设的实验平台和科研实验室有哪些？"
    ]
    print("\n开始执行测试样例...")
    for i, q in enumerate(required_questions, 1):
        print(f"\n=== 问题 {i}/5 ===")
        print(f"Q: {q}")
        ans = get_ai_answer(q)
        print(f"A: {ans}")
        print("-" * 50)
    print("\n所有测试样例执行完成！")


# 终端交互主逻辑
def main():
    print("="*60)
    print("🎓 中山大学人工智能学院资料问答系统")
    print("="*60)
    print("\n操作说明：")
    print("1. 输入 'test' 运行预设测试样例")
    print("2. 输入问题获取智能回答")
    print("3. 输入 'exit' 退出程序")
    print("-"*60)
    
    while True:
        # 获取用户输入
        question = input("\n请输入你的问题（输入'exit'退出，'test'运行测试样例）：").strip()
        
        # 退出逻辑
        if question.lower() == "exit":
            print("👋 程序已退出，再见！")
            break
        
        # 运行测试样例
        if question.lower() == "test":
            run_test_cases()
            continue
        
        # 空输入处理
        if not question:
            print("请输入有效问题！")
            continue
        
        # 获取并输出回答
        try:
            print("AI 正在思考...")
            ans = get_ai_answer(question)
            print("\n智能回答：")
            print(ans)
            
        except Exception as e:
            print(f"出错了：{str(e)}")

if __name__ == "__main__":
    main()