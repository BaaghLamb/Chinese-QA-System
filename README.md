# 中山大学人工智能学院资料问答系统

基于 **BM25、向量检索、重排序** 的混合检索 RAG 项目，使用中山大学人工智能学院官网资料构建本地知识库，实现轻量、高效、可离线的中文问答系统。


## 项目简介
本项目是一个 **轻量级本地知识库问答系统**，以中山大学人工智能学院公开资料为数据源，采用 **Hybrid RAG** 架构，结合 **关键词检索**、**语义向量检索**、**重排序** 技术，精准回答学院相关问题，包括成立时间、研究方向、师资、育人理念、科研平台等。

系统分为三部分：
- `main.py`：RAG 核心引擎，负责检索、重排与答案提取
- `api.py`：FastAPI 后端接口
- `frontend.html`：极简对话前端


## 🛠 技术栈
- **后端语言**：Python 3.8+
- **Web 框架**：FastAPI
- **检索引擎**：BM25Okapi + text2vec-base-chinese
- **重排序模型**：bge-reranker-base
- **分词工具**：jieba
- **前端**：原生 HTML/CSS/JS


## 数据来源
知识库内容来自[中山大学人工智能学院官网公开资料](https://sai.sysu.edu.cn/basic/393)


## 模型来源
项目依赖以下预训练模型，需手动下载并放置于项目根目录：
- 向量模型：[shibing624/text2vec-base-chinese](https://huggingface.co/shibing624/text2vec-base-chinese)
- 重排序模型：[BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base)


## 项目结构
Chinese-QA-System/   
├── main.py  # RAG 核心    
├── api.py  # FastAPI 接口   
├── frontend.html  # 前端   
├── college_doc.txt  # 知识库   
├── text2vec-base-chinese/   
├── bge-reranker-base/    
└── requirements.txt   
模型需手动下载并放在项目目录


## 运行步骤
### 1. 安装依赖
`pip install -r requirements.txt`

### 2. 启动后端
`python api.py`

### 3. 打开前端
直接双击项目目录中的 frontend.html，在浏览器中打开，即可在网页中对话。

## 运行效果示例
![问答对话界面](assets/示例.png)
