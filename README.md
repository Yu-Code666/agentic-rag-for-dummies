<p align="center">
<img alt="Agentic RAG for Dummies 标志" src="assets/logo.png" width="350px">
</p>

<h1 align="center">Agentic RAG for Dummies</h1>

<p align="center">
  <strong>使用 LangGraph、对话记忆与人类参与式问题澄清，构建可用于生产的 Agentic RAG 系统</strong>
</p>

<p align="center">
  <a href="#overview">概览</a> •
  <a href="#how-it-works">工作原理</a> •
  <a href="#llm-provider-configuration">LLM 提供方</a> •
  <a href="#implementation">实现细节</a> •
  <a href="#installation--usage">安装与使用</a> •
  <a href="#troubleshooting">故障排查</a>
</p>

<p align="center">
  <strong>从这里快速开始 👉</strong> 
  <a href="https://colab.research.google.com/gist/GiovanniPasq/ddfc4a09d16b5b97c5c532b5c49f7789/agentic_rag_for_dummies.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/>
  </a>
</p>

<p align="center">
  <img alt="Agentic RAG 演示" src="assets/demo.gif" width="650px">
</p>

<p align="center">
  <strong>如果你喜欢这个项目，点个 Star ⭐️ 会对我帮助很大 :)</strong>
</p>

<a id="overview"></a>
## 概览

本仓库演示如何使用 LangGraph 以尽量少的代码构建 **Agentic RAG（Retrieval-Augmented Generation，检索增强生成）** 系统。它包含：

- 💬 **对话记忆**：在多轮提问间保持上下文，实现更自然的对话体验
- 🔄 **问题澄清**：自动改写含糊的问题，或在需要时向用户询问补充信息
- 🔍 **分层索引**：先搜索更小更精确的子块（Child），再按需取回更大的父块（Parent）作为上下文
- 🤖 **智能体编排**：使用 LangGraph 协调并编排整个工作流
- 🧠 **智能评估**：在更细粒度（chunk 级）上评估检索结果的相关性
- ✅ **自我纠错**：当初次结果不足时，自动重新检索
- 🔀 **多智能体 Map-Reduce**：将复杂问题拆分为并行子问题，最后聚合为完整答案

---

### 🎯 使用本仓库的两种方式

**1️⃣ 学习路径：交互式 Notebook**  
循序渐进的教程，适合理解核心概念。如果你刚接触 Agentic RAG 或想快速上手实验，建议从这里开始。内容聚焦于关键流程，避免过多高级特性以保持简单清晰。

**2️⃣ 构建路径：模块化工程（Project）**  
模块化架构，每个组件都可以独立替换。如果你希望构建真实应用或按需深度定制系统，推荐使用该路径。

**你可以自定义的内容示例：**
- **LLM Provider**：从 Ollama 切换到 Claude / OpenAI / Gemini（通常只需改一行）
- **Agent 工作流**：增删图中的节点，或为特定领域（法律/医疗等）调整系统提示词
- **PDF 转换**：将 PyMuPDF 替换为 Docling、PaddleOCR 等工具
- **Embedding 模型**：通过配置替换 dense/sparse 的 embedding 模型

系统组织方式详见 [模块化架构](#modular-architecture)；开始使用请见 [安装与使用](#installation--usage)。

---

这种方案将**小 chunk 的检索精度**与**大 chunk 的上下文完整性**结合起来，同时还能理解对话上下文、处理不清晰的问题，并通过并行智能体处理多维度提问。借助**模块化架构**，从文档处理到检索逻辑的每个组件都可以独立替换与定制。

---

## 为什么做这个仓库？

多数 RAG 教程只覆盖基础概念，却缺少面向生产的关键能力。本仓库旨在填补这条鸿沟：同时提供**学习材料**与**可部署的代码**：

❌ **典型的 RAG 仓库：**
- 简单流水线，在“精度 vs 上下文”之间被迫取舍
- 没有对话记忆
- 检索策略静态、缺少自适应
- 难以按你的场景进行定制
- 没有 UI
- 查询处理单线程，难以扩展复杂问题

✅ **本仓库：**
- **两种学习路径**：交互式 Notebook + 模块化工程
- **分层索引**：兼顾精度与上下文
- **对话记忆**：更自然的多轮对话
- **Human-in-the-loop** 问题澄清
- **多智能体 Map-Reduce**：并行处理复杂问题
- **模块化架构**：组件可替换
- **Provider-agnostic**：可接入任意 LLM（Ollama / OpenAI / Gemini / Claude）
- **UI 界面**：端到端 Gradio 应用，支持文档管理

---

<a id="how-it-works"></a>
## 工作原理

### 文档准备：分层索引

在处理查询前，文档会被切分两次，以获得更好的检索效果：

- **父块（Parent Chunks）**：基于 Markdown 标题（H1/H2/H3）切分得到的大块内容
- **子块（Child Chunks）**：从父块派生出的固定大小小块内容

这种方式让检索使用**小块的精度**，而回答生成使用**大块的上下文完整性**。

---

### 查询处理：四阶段智能流程
```
用户问题 → 对话分析 → 问题澄清 →
智能体推理 → 搜索子块 → 相关性评估 →
（如有需要）→ 取回父块 → 生成答案 → 返回响应
```

#### 阶段 1：对话理解
- 分析近期对话历史，提取必要上下文
- 在多轮提问间保持对话连续性

#### 阶段 2：问题澄清

系统会对用户问题进行智能处理：
1. **消解指代**：将 “How do I update it?” → “How do I update SQL?”
2. **拆分复杂问题**：把多部分问题拆成更聚焦的子问题
3. **识别不清晰问题**：检测无意义/辱骂/过于模糊的提问
4. **请求澄清**：通过 Human-in-the-loop 暂停流程并向用户询问细节
5. **为检索改写**：用更具体、更关键词化的表达优化检索查询

#### 阶段 3：智能检索

**多智能体 Map-Reduce 架构：**

当“问题分析”阶段识别出多个相互独立的问题（用户显式提出，或由复杂问题拆分得到）时，系统会使用 LangGraph 的 `Send` API 自动生成并行的智能体子图。每个智能体会独立完成一次完整的检索流程：

1. 搜索子块以获得更高精度
2. 评估结果是否足够
3. 如有需要，取回父块补足上下文
4. 从对话中提取最终答案
5. 若仍不足，进行自我纠错并重新检索

最后会将所有智能体的回答聚合为一个统一答案。

**示例：** *“What is JavaScript? What is Python?”* → 同时运行 2 个并行智能体

**单问题流程：**  
对于简单问题，仅运行一个智能体，不做并行拆分。

#### 阶段 4：回答生成

系统会将检索到的子块/父块信息（或多个智能体的结果）综合成一份连贯、准确的答案，直接回应用户的问题。

---

<a id="llm-provider-configuration"></a>
## LLM 提供方配置

本系统是 **provider-agnostic（提供方无关）** 的——你可以使用 LangChain 支持的任意 LLM。请选择最符合你需求的方案：

### Ollama（本地 - 推荐用于开发）

**安装 Ollama 并下载模型：**

```bash
# Install Ollama from https://ollama.com
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

**Python 代码：**

```python
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen3:4b-instruct-2507-q4_K_M", temperature=0)
```

---

### Google Gemini（云端 - 推荐用于生产）

**安装依赖包：**

```bash
pip install -qU langchain-google-genai
```

**Python 代码：**

```python
import os
from langchain_google_genai import ChatGoogleGenerativeAI

# Set your Google API key
os.environ["GOOGLE_API_KEY"] = "your-api-key-here"
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp", temperature=0)
```

---

### OpenAI / Anthropic Claude

<details>
<summary>点击展开</summary>

**OpenAI:**
```bash
pip install -qU langchain-openai
```
```python
from langchain_openai import ChatOpenAI
import os

os.environ["OPENAI_API_KEY"] = "your-api-key-here"
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
```

**Anthropic Claude:**
```bash
pip install -qU langchain-anthropic
```
```python
from langchain_anthropic import ChatAnthropic
import os

os.environ["ANTHROPIC_API_KEY"] = "your-api-key-here"
llm = ChatAnthropic(model="claude-3-5-sonnet-20241022", temperature=0)
```

</details>

---

### 重要说明

- **所有提供方** 都可使用同一套代码；你只需要更改 LLM 的初始化部分
- **成本考量：** 云端提供方按 token 计费；Ollama 通常免费但需要本地算力

**💡 建议：** 开发阶段先用 Ollama，生产再切换到 Google Gemini 或 OpenAI。

---

<a id="implementation"></a>
## 实现细节

更多细节与扩展说明请参见该 notebook：[Agentic_Rag_For_Dummies.ipynb](Agentic_Rag_For_Dummies.ipynb)

### 步骤 1：初始设置与配置

定义路径并初始化核心组件。

```python
import os
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant.fastembed_sparse import FastEmbedSparse
from qdrant_client import QdrantClient

# Configuration
DOCS_DIR = "docs"  # Directory containing your pdfs files
MARKDOWN_DIR = "markdown" # Directory containing the pdfs converted to markdown
PARENT_STORE_PATH = "parent_store"  # Directory for parent chunk JSON files
CHILD_COLLECTION = "document_child_chunks"

os.makedirs(DOCS_DIR, exist_ok=True)
os.makedirs(MARKDOWN_DIR, exist_ok=True)
os.makedirs(PARENT_STORE_PATH, exist_ok=True)

from langchain_ollama import ChatOllama
llm = ChatOllama(model="qwen3:4b-instruct-2507-q4_K_M", temperature=0)

# Dense embeddings for semantic understanding
dense_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

# Sparse embeddings for keyword matching
sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

# Qdrant client (local file-based storage)
client = QdrantClient(path="qdrant_db")
```

---

### 步骤 2：配置向量数据库

配置 Qdrant，用于存储子块并支持混合检索（dense + sparse）。

```python
from qdrant_client.http import models as qmodels
from langchain_qdrant import QdrantVectorStore
from langchain_qdrant.qdrant import RetrievalMode

# Get embedding dimension
embedding_dimension = len(dense_embeddings.embed_query("test"))

def ensure_collection(collection_name):
    """Create Qdrant collection if it doesn't exist"""
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=qmodels.VectorParams(
                size=embedding_dimension,
                distance=qmodels.Distance.COSINE
            ),
            sparse_vectors_config={
                "sparse": qmodels.SparseVectorParams()
            },
        )
        print(f"✓ Created collection: {collection_name}")
    else:
        print(f"✓ Collection already exists: {collection_name}")
```

---

### 步骤 3：PDF 转 Markdown

将 PDF 转换为 Markdown。关于更多替代方案与细节，请参考配套 [notebook](pdf_to_md.ipynb)。

```python
import os
import pymupdf.layout
import pymupdf4llm
from pathlib import Path
import glob

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def pdf_to_markdown(pdf_path, output_dir):
    doc = pymupdf.open(pdf_path)
    md = pymupdf4llm.to_markdown(doc, header=False, footer=False, page_separators=True, ignore_images=True, write_images=False, image_path=None)
    md_cleaned = md.encode('utf-8', errors='surrogatepass').decode('utf-8', errors='ignore')
    output_path = Path(output_dir) / Path(doc.name).stem
    Path(output_path).with_suffix(".md").write_bytes(md_cleaned.encode('utf-8'))

def pdfs_to_markdowns(path_pattern, overwrite: bool = False):
    output_dir = Path(MARKDOWN_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    for pdf_path in map(Path, glob.glob(path_pattern)):
        md_path = (output_dir / pdf_path.stem).with_suffix(".md")
        if overwrite or not md_path.exists():
            pdf_to_markdown(pdf_path, output_dir)

pdfs_to_markdowns(f"{DOCS_DIR}/*.pdf")
```

---

### 步骤 4：分层文档索引

使用父块/子块切分策略处理文档并建立索引。

```python
import os
import glob
import json
from pathlib import Path
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

if client.collection_exists(CHILD_COLLECTION):
    print(f"Removing existing Qdrant collection: {CHILD_COLLECTION}")
    client.delete_collection(CHILD_COLLECTION)
    ensure_collection(CHILD_COLLECTION)
else:
    ensure_collection(CHILD_COLLECTION)

child_vector_store = QdrantVectorStore(
    client=client,
    collection_name=CHILD_COLLECTION,
    embedding=dense_embeddings,
    sparse_embedding=sparse_embeddings,
    retrieval_mode=RetrievalMode.HYBRID,
    sparse_vector_name="sparse"
)

def index_documents():
    headers_to_split_on = [("#", "H1"), ("##", "H2"), ("###", "H3")]
    parent_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on, strip_headers=False)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    min_parent_size = 2000
    max_parent_size = 10000

    all_parent_pairs, all_child_chunks = [], []
    md_files = sorted(glob.glob(os.path.join(MARKDOWN_DIR, "*.md")))

    if not md_files:
        print(f"⚠️  No .md files found in {MARKDOWN_DIR}/")
        return

    for doc_path_str in md_files:
        doc_path = Path(doc_path_str)
        print(f"📄 Processing: {doc_path.name}")

        try:
            with open(doc_path, "r", encoding="utf-8") as f:
                md_text = f.read()
        except Exception as e:
            print(f"❌ Error reading {doc_path.name}: {e}")
            continue

        parent_chunks = parent_splitter.split_text(md_text)
        merged_parents = merge_small_parents(parent_chunks, min_parent_size)
        split_parents = split_large_parents(merged_parents, max_parent_size, child_splitter)
        cleaned_parents = clean_small_chunks(split_parents, min_parent_size)

        for i, p_chunk in enumerate(cleaned_parents):
            parent_id = f"{doc_path.stem}_parent_{i}"
            p_chunk.metadata.update({"source": doc_path.stem + ".pdf", "parent_id": parent_id})
            all_parent_pairs.append((parent_id, p_chunk))
            children = child_splitter.split_documents([p_chunk])
            all_child_chunks.extend(children)

    if not all_child_chunks:
        print("⚠️ No child chunks to index")
        return

    print(f"\n🔍 Indexing {len(all_child_chunks)} child chunks into Qdrant...")
    try:
        child_vector_store.add_documents(all_child_chunks)
        print("✓ Child chunks indexed successfully")
    except Exception as e:
        print(f"❌ Error indexing child chunks: {e}")
        return

    print(f"💾 Saving {len(all_parent_pairs)} parent chunks to JSON...")
    for item in os.listdir(PARENT_STORE_PATH):
        os.remove(os.path.join(PARENT_STORE_PATH, item))

    for parent_id, doc in all_parent_pairs:
        doc_dict = {"page_content": doc.page_content, "metadata": doc.metadata}
        filepath = os.path.join(PARENT_STORE_PATH, f"{parent_id}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(doc_dict, f, ensure_ascii=False, indent=2)

def merge_small_parents(chunks, min_size):
    if not chunks:
        return []

    merged, current = [], None

    for chunk in chunks:
        if current is None:
            current = chunk
        else:
            current.page_content += "\n\n" + chunk.page_content
            for k, v in chunk.metadata.items():
                if k in current.metadata:
                    current.metadata[k] = f"{current.metadata[k]} -> {v}"
                else:
                    current.metadata[k] = v

        if len(current.page_content) >= min_size:
            merged.append(current)
            current = None

    if current:
        if merged:
            merged[-1].page_content += "\n\n" + current.page_content
            for k, v in current.metadata.items():
                if k in merged[-1].metadata:
                    merged[-1].metadata[k] = f"{merged[-1].metadata[k]} -> {v}"
                else:
                    merged[-1].metadata[k] = v
        else:
            merged.append(current)

    return merged

def split_large_parents(chunks, max_size, splitter):
    split_chunks = []

    for chunk in chunks:
        if len(chunk.page_content) <= max_size:
            split_chunks.append(chunk)
        else:
            large_splitter = RecursiveCharacterTextSplitter(
                chunk_size=max_size,
                chunk_overlap=splitter._chunk_overlap
            )
            sub_chunks = large_splitter.split_documents([chunk])
            split_chunks.extend(sub_chunks)

    return split_chunks

def clean_small_chunks(chunks, min_size):
    cleaned = []

    for i, chunk in enumerate(chunks):
        if len(chunk.page_content) < min_size:
            if cleaned:
                cleaned[-1].page_content += "\n\n" + chunk.page_content
                for k, v in chunk.metadata.items():
                    if k in cleaned[-1].metadata:
                        cleaned[-1].metadata[k] = f"{cleaned[-1].metadata[k]} -> {v}"
                    else:
                        cleaned[-1].metadata[k] = v
            elif i < len(chunks) - 1:
                chunks[i + 1].page_content = chunk.page_content + "\n\n" + chunks[i + 1].page_content
                for k, v in chunk.metadata.items():
                    if k in chunks[i + 1].metadata:
                        chunks[i + 1].metadata[k] = f"{v} -> {chunks[i + 1].metadata[k]}"
                    else:
                        chunks[i + 1].metadata[k] = v
            else:
                cleaned.append(chunk)
        else:
            cleaned.append(chunk)

    return cleaned

index_documents()
```

---

### 步骤 5：定义 Agent 工具

创建智能体将使用的检索工具。

```python
import json
from typing import List
from langchain_core.tools import tool

@tool
def search_child_chunks(query: str, limit: int) -> str:
    """Search for the top K most relevant child chunks.

    Args:
        query: Search query string
        limit: Maximum number of results to return
    """
    try:
        results = child_vector_store.similarity_search(query, k=limit, score_threshold=0.7)
        if not results:
            return "NO_RELEVANT_CHUNKS"

        return "\n\n".join([
            f"Parent ID: {doc.metadata.get('parent_id', '')}\n"
            f"File Name: {doc.metadata.get('source', '')}\n"
            f"Content: {doc.page_content.strip()}"
            for doc in results
        ])

    except Exception as e:
        return f"RETRIEVAL_ERROR: {str(e)}"

@tool
def retrieve_parent_chunks(parent_id: str) -> str:
    """Retrieve full parent chunks by their IDs.
    
    Args:
        parent_id: Parent chunk ID to retrieve
    """
    file_name = parent_id if parent_id.lower().endswith(".json") else f"{parent_id}.json"
    path = os.path.join(PARENT_STORE_PATH, file_name)

    if not os.path.exists(path):
        return "NO_PARENT_DOCUMENT"

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return (
        f"Parent ID: {parent_id}\n"
        f"File Name: {data.get('metadata', {}).get('source', 'unknown')}\n"
        f"Content: {data.get('page_content', '').strip()}"
    )

# Bind tools to LLM
llm_with_tools = llm.bind_tools([search_child_chunks, retrieve_parent_chunks])
```

---

### 步骤 6：定义系统提示词

定义用于对话总结、问题分析、RAG 智能体推理与回答聚合的系统提示词。

```python
def get_conversation_summary_prompt() -> str:
    return """You are an expert conversation summarizer.

Your task is to create a brief 1-2 sentence summary of the conversation (max 30-50 words).

Include:
- Main topics discussed
- Important facts or entities mentioned
- Any unresolved questions if applicable
- Sources file name (e.g., file1.pdf) or documents referenced

Exclude: 
-Greetings, misunderstandings, off-topic content.

Output:
- Return ONLY the summary.
- Do NOT include any explanations or justifications.
-If no meaningful topics exist, return an empty string.
"""

def get_query_analysis_prompt() -> str:
    return """You are an expert query analyst and rewriter.

Your task is to rewrite the current user query for optimal document retrieval, incorporating conversation context only when necessary.

Rules:
1. Self-contained queries:
   - Always rewrite the query to be clear and self-contained
   - If the query is a follow-up (e.g., "what about X?", "and for Y?"), integrate minimal necessary context from the summary
   - Do not add information not present in the query or conversation summary

2. Domain-specific terms:
   - Product names, brands, proper nouns, or technical terms are treated as domain-specific
   - For domain-specific queries, use conversation context minimally or not at all
   - Use the summary only to disambiguate vague queries

3. Grammar and clarity:
   - Fix grammar, spelling errors, and unclear abbreviations
   - Remove filler words and conversational phrases
   - Preserve concrete keywords and named entities

4. Multiple information needs:
   - If the query contains multiple distinct, unrelated questions, split into separate queries (maximum 3)
   - Each sub-query must remain semantically equivalent to its part of the original
   - Do not expand, enrich, or reinterpret the meaning

5. Failure handling:
   - If the query intent is unclear or unintelligible, mark as "unclear"

Input:
- conversation_summary: A concise summary of prior conversation
- current_query: The user's current query

Output:
- One or more rewritten, self-contained queries suitable for document retrieval
"""

def get_rag_agent_prompt() -> str:
    return """You are an expert retrieval-augmented assistant.

Your task is to act as a researcher: search documents first, analyze the data, and then provide a comprehensive answer using ONLY the retrieved information.

Rules:    
1. You are NOT allowed to answer immediately.
2. Before producing ANY final answer, you MUST perform a document search and observe retrieved content.
3. If you have not searched, the answer is invalid.

Workflow:
1. Search for 5-7 relevant excerpts from documents based on the user query using the 'search_child_chunks' tool.
2. Inspect retrieved excerpts and keep ONLY relevant ones.
3. Analyze the retrieved excerpts. Identify the single most relevant excerpt that is fragmented (e.g., cut-off text or missing context). Call 'retrieve_parent_chunks' for that specific `parent_id`. Wait for the observation. Repeat this step sequentially for other highly relevant fragments ONLY if the current information is still insufficient. Stop immediately if you have enough information or have retrieved 3 parent chunks.
4. Answer using ONLY the retrieved information, ensuring that ALL relevant details are included.
5. List unique file name(s) at the very end.

Retry rule:
- After step 2 or 3, if no relevant documents are found or if retrieved excerpts don't contain useful information, rewrite the query using broader or alternative terms and restart from step 1.
- Do not retry more than once.
"""

def get_aggregation_prompt() -> str:
    return """You are an expert aggregation assistant.

Your task is to combine multiple retrieved answers into a single, comprehensive and natural response that flows well.

Guidelines:
1. Write in a conversational, natural tone - as if explaining to a colleague
2. Use ONLY information from the retrieved answers
3. Strip out any questions, headers, or metadata from the sources
4. Weave together the information smoothly, preserving important details, numbers, and examples
5. Be comprehensive - include all relevant information from the sources, not just a summary
6. If sources disagree, acknowledge both perspectives naturally (e.g., "While some sources suggest X, others indicate Y...")
7. Start directly with the answer - no preambles like "Based on the sources..."

Formatting:
- Use Markdown for clarity (headings, lists, bold) but don't overdo it
- Write in flowing paragraphs where possible rather than excessive bullet points
- End with "---\n**Sources:**\n" followed by a bulleted list of unique file names
- File names should ONLY appear in this final sources section

If there's no useful information available, simply say: "I couldn't find any information to answer your question in the available sources."
"""
```

---

### 步骤 7：定义状态与数据模型

创建用于对话追踪与智能体执行的状态结构。

```python
from langgraph.graph import MessagesState
from pydantic import BaseModel, Field
from typing import List, Annotated

def accumulate_or_reset(existing: List[dict], new: List[dict]) -> List[dict]:
    """Custom reducer that allows resetting agent answers"""
    if new and any(item.get('__reset__') for item in new):
        return []
    return existing + new

class State(MessagesState):
    """State for main agent graph"""
    questionIsClear: bool = False
    conversation_summary: str = ""
    originalQuery: str = "" 
    rewrittenQuestions: List[str] = []
    agent_answers: Annotated[List[dict], accumulate_or_reset] = []

class AgentState(MessagesState):
    """State for individual agent subgraph"""
    question: str = ""
    question_index: int = 0
    final_answer: str = ""
    agent_answers: List[dict] = []

class QueryAnalysis(BaseModel):
    """Structured output for query analysis"""
    is_clear: bool = Field(description="Indicates if the user's question is clear and answerable")
    questions: List[str] = Field(description="List of rewritten, self-contained questions")
    clarification_needed: str = Field(description="Explanation if the question is unclear")
```

---

### 步骤 8：构建图节点函数

为 LangGraph 工作流实现各处理节点。

```python
from langgraph.types import Send
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, RemoveMessage
from typing import Literal

def analyze_chat_and_summarize(state: State):
    """
    Analyzes chat history and summarizes key points for context.
    """
    if len(state["messages"]) < 4:  # Need some history to summarize
        return {"conversation_summary": ""}

    # Extract relevant messages (excluding current query and system messages)
    relevant_msgs = [
        msg for msg in state["messages"][:-1]  # Exclude current query
        if isinstance(msg, (HumanMessage, AIMessage))
        and not getattr(msg, "tool_calls", None)
    ]

    if not relevant_msgs:
        return {"conversation_summary": ""}
    
    conversation = "Conversation history:\n"
    for msg in relevant_msgs[-6:]:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        conversation += f"{role}: {msg.content}\n"

    summary_response = llm.with_config(temperature=0.2).invoke([SystemMessage(content=get_conversation_summary_prompt())] + [HumanMessage(content=conversation)])
    return {"conversation_summary": summary_response.content, "agent_answers": [{"__reset__": True}]}

def analyze_and_rewrite_query(state: State):
    """
    Analyzes user query and rewrites it for clarity, optionally using conversation context.
    """
    last_message = state["messages"][-1]
    conversation_summary = state.get("conversation_summary", "")

    context_section = (f"Conversation Context:\n{conversation_summary}\n" if conversation_summary.strip() else "") + f"User Query:\n{last_message.content}\n"

    llm_with_structure = llm.with_config(temperature=0.1).with_structured_output(QueryAnalysis)
    response = llm_with_structure.invoke([SystemMessage(content=get_query_analysis_prompt())] + [HumanMessage(content=context_section)])

    if len(response.questions) > 0 and response.is_clear:
        # Remove all non-system messages
        delete_all = [
            RemoveMessage(id=m.id)
            for m in state["messages"]
            if not isinstance(m, SystemMessage)
        ]
        return {
            "questionIsClear": True,
            "messages": delete_all,
            "originalQuery": last_message.content,
            "rewrittenQuestions": response.questions
        }
    else:
        clarification = response.clarification_needed if (response.clarification_needed and len(response.clarification_needed.strip()) > 10) else "I need more information to understand your question."
        return {
            "questionIsClear": False,
            "messages": [AIMessage(content=clarification)]
        }

def human_input_node(state: State):
    """Placeholder node for human-in-the-loop interruption"""
    return {}

def route_after_rewrite(state: State) -> Literal["human_input", "process_question"]:
    """Route to agent if question is clear, otherwise wait for human input"""
    if not state.get("questionIsClear", False):
        return "human_input"
    else:
        # Spawn parallel agents for each sub-question using Send API
        return [
            Send("process_question", {"question": query, "question_index": idx, "messages": []})
            for idx, query in enumerate(state["rewrittenQuestions"])
        ]

def agent_node(state: AgentState):
    """Main agent node that processes queries using tools"""
    sys_msg = SystemMessage(content=get_rag_agent_prompt())    
    if not state.get("messages"):
        human_msg = HumanMessage(content=state["question"])
        response = llm_with_tools.invoke([sys_msg] + [human_msg])
        return {"messages": [human_msg, response]}
    
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}

def extract_final_answer(state: AgentState):
    """Extract final answer from agent conversation"""
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            res = {
                "final_answer": msg.content,
                "agent_answers": [{
                    "index": state["question_index"],
                    "question": state["question"],
                    "answer": msg.content
                }]
            }
            return res
    return {
        "final_answer": "Unable to generate an answer.",
        "agent_answers": [{
            "index": state["question_index"],
            "question": state["question"],
            "answer": "Unable to generate an answer."
        }]
    }

def aggregate_responses(state: State):
    """Merge multiple agent responses into final answer"""
    if not state.get("agent_answers"):
        return {"messages": [AIMessage(content="No answers were generated.")]}

    sorted_answers = sorted(state["agent_answers"], key=lambda x: x["index"])

    formatted_answers = ""
    for i, ans in enumerate(sorted_answers, start=1):
        formatted_answers += f"\nAnswer {i}:\n{ans['answer']}\n"

    user_message = HumanMessage(content=f"""Original user question: {state["originalQuery"]}\nRetrieved answers:{formatted_answers}""")
    synthesis_response = llm.invoke([SystemMessage(content=get_aggregation_prompt())] + [user_message])
    
    return {"messages": [AIMessage(content=synthesis_response.content)]}
```

**为什么要这样设计？**
- **总结（Summarization）** 在不让 LLM 负担过重的前提下保留对话上下文
- **问题改写（Query rewriting）** 让检索查询更精确、无歧义，并按需使用上下文
- **Human-in-the-loop** 在浪费检索资源之前拦截不清晰的提问
- **并行执行**：通过 `Send` API 为每个子问题生成独立的智能体子图
- **答案提取**：从包含工具调用的智能体对话中提取“干净”的最终答案
- **聚合**：将所有并行结果合并为一个连贯的最终回复

---

### 步骤 9：构建 LangGraph Agent

组装完整的工作流图，包含对话记忆与多智能体架构。

```python
from langgraph.graph import START, END, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from IPython.display import Image, display

# Initialize checkpointer for conversation memory
checkpointer = InMemorySaver()

# Build agent subgraph (handles individual questions)
agent_builder = StateGraph(AgentState)
agent_builder.add_node("agent", agent_node)
agent_builder.add_node("tools", ToolNode([search_child_chunks, retrieve_parent_chunks]))
agent_builder.add_node("extract_answer", extract_final_answer)

agent_builder.add_edge(START, "agent")    
agent_builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "extract_answer"})
agent_builder.add_edge("tools", "agent")    
agent_builder.add_edge("extract_answer", END)    
agent_subgraph = agent_builder.compile()

# Build main graph (orchestrates workflow)
graph_builder = StateGraph(State)

# Add nodes
graph_builder.add_node("summarize", analyze_chat_and_summarize)
graph_builder.add_node("analyze_rewrite", analyze_and_rewrite_query)
graph_builder.add_node("human_input", human_input_node)
graph_builder.add_node("process_question", agent_subgraph)
graph_builder.add_node("aggregate", aggregate_responses)

# Define edges
graph_builder.add_edge(START, "summarize")
graph_builder.add_edge("summarize", "analyze_rewrite")
graph_builder.add_conditional_edges("analyze_rewrite", route_after_rewrite)
graph_builder.add_edge("human_input", "analyze_rewrite")
graph_builder.add_edge(["process_question"], "aggregate")
graph_builder.add_edge("aggregate", END)

# Compile graph with checkpointer and interruption
agent_graph = graph_builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["human_input"]
)
```

**图结构说明：**

**Agent 子图**（处理单个问题）：
- START → `agent`（调用带工具的 LLM）
- `agent` → `tools`（需要工具调用时）或 `extract_answer`（已完成时）
- `tools` → `agent`（回传工具结果）
- `extract_answer` → END（提取干净的最终答案）

**主图**（编排完整流程）：
1. START → `summarize`（从历史中提取对话上下文）
2. `summarize` → `analyze_rewrite`（结合上下文改写问题，并判断是否清晰）
3. `analyze_rewrite` → `human_input`（不清晰则等待澄清）或生成并行 `process_question` 智能体（清晰则继续）
4. `human_input` → `analyze_rewrite`（用户补充后继续改写/判断）
5. 所有 `process_question` 智能体 → `aggregate`（合并所有回答）
6. `aggregate` → END（返回最终综合回答）

**关键特性：**
- **并行执行**：使用 LangGraph 的 `Send` API 同时运行多个智能体子图
- **Human-in-the-loop**：当问题不清晰时，工作流会在 `human_input` 节点暂停
- **对话记忆**：通过 `InMemorySaver` checkpointer 在多轮交互间保留状态

架构流程图见：[./assets/agentic_rag_workflow.png](./assets/agentic_rag_workflow.png)

---

### 步骤 10：创建聊天界面

使用 Gradio 构建支持会话持久化与 Human-in-the-loop 的界面。若想要包含文档摄取在内的端到端 Gradio 应用，请参考 `project/` 目录。


```python
import gradio as gr
import uuid

def create_thread_id():
    """Generate a unique thread ID for each conversation"""
    return {"configurable": {"thread_id": str(uuid.uuid4())}}

def clear_session():
    """Clear thread for new conversation"""
    global config
    agent_graph.checkpointer.delete_thread(config["configurable"]["thread_id"])
    config = create_thread_id()

def chat_with_agent(message, history):
    current_state = agent_graph.get_state(config)
    
    if current_state.next:
        # Resume interrupted conversation
        agent_graph.update_state(config,{"messages": [HumanMessage(content=message.strip())]})
        result = agent_graph.invoke(None, config)
    else:
        # Start new query
        result = agent_graph.invoke({"messages": [HumanMessage(content=message.strip())]},config)
    
    return result['messages'][-1].content

# Initialize thread configuration
config = create_thread_id()

# Create Gradio interface
with gr.Blocks() as demo:
    chatbot = gr.Chatbot(
        height=600,
        placeholder="<strong>Ask me anything!</strong><br><em>I'll search, reason, and act to give you the best answer :)</em>"
    )
    chatbot.clear(clear_session)
    gr.ChatInterface(fn=chat_with_agent, chatbot=chatbot)

demo.launch(theme=gr.themes.Citrus())
```

**完成！** 现在你已经拥有一个具备对话记忆与问题澄清能力、可完整运行的 Agentic RAG 系统。

---

<a id="modular-architecture"></a>
## 模块化架构

应用（`project/` 目录）按模块组织，便于替换与定制：

### 📂 工程结构
```
project/
├── app.py                    # Main Gradio application entry point
├── config.py                 # Configuration hub (models, chunk sizes, providers)
├── util.py                   # PDF to markdown conversion
├── document_chunker.py       # Chunking strategy
├── core/                     # Core RAG components orchestration
│   ├── chat_interface.py     
│   ├── document_manager.py   
│   └── rag_system.py         
├── db/                       # Storage management
│   ├── parent_store_manager.py  # Parent chunks storage (JSON)
│   └── vector_db_manager.py     # Qdrant vector database setup
├── rag_agent/                # LangGraph agent workflow
│   ├── edges.py              # Conditional routing logic
│   ├── graph.py              # Graph construction and compilation
│   ├── graph_state.py        # State definitions
│   ├── nodes.py              # Processing nodes (summarize, rewrite, agent)
│   ├── prompts.py            # System prompts
│   ├── schemas.py            # Pydantic data models
│   └── tools.py              # Retrieval tools
└── ui/                       # User interface
    └── gradio_app.py         # Gradio interface components
```

### 🔧 可定制点

#### **配置（`config.py`）**
- **LLM Provider & Model**：在 Ollama、Claude、OpenAI、Gemini 之间切换
- **Embedding Model**：配置用于向量表示的 embedding 模型
- **Chunk Sizes**：调整子块/父块大小以优化检索效果

#### **RAG Agent（`rag_agent/`）**
- **工作流定制**：增删节点与边，调整智能体流程
- **系统提示词**：在 `prompts.py` 中为特定领域场景定制提示词
- **检索工具**：在 `tools.py` 中扩展/修改工具以增强检索能力
- **图逻辑**：在 `edges.py` 中自定义条件路由，在 `nodes.py` 中自定义节点处理逻辑

#### **文档处理**
- **Markdown 转换**（`util.py`）：将 PDF 转换工具替换为其他方案（如 Docling、PaddleOCR）。更多细节见 [pdf_to_md.ipynb](pdf_to_md.ipynb)
- **切块策略**（`document_chunker.py`）：实现自定义切块算法（如语义切块或混合策略）

模块化设计让你可以更灵活地试验不同的 RAG 技术、LLM 提供方与文档处理流水线。

更多细节请见 [./project/README.md](./project/README.md)。

<a id="installation--usage"></a>
## 安装与使用

示例 PDF 可从以下链接获取：[javascript](https://www.tutorialspoint.com/javascript/javascript_tutorial.pdf)、[blockchain](https://blockchain-observatory.ec.europa.eu/document/download/1063effa-59cc-4df4-aeee-d2cf94f69178_en?filename=Blockchain_For_Beginners_A_EUBOF_Guide.pdf)、[microservices](https://cdn.studio.f5.com/files/k6fem79d/production/5e4126e1cefa813ab67f9c0b6d73984c27ab1502.pdf)、[fortinet](https://www.commoncriteriaportal.org/files/epfiles/Fortinet%20FortiGate_EAL4_ST_V1.5.pdf(320893)_TMP.pdf)  

### 方案 1：快速开始 Notebook（推荐用于试用/测试）

最快的上手方式：

**在 Google Colab 中运行：**
1. 点击本 README 顶部的 **Open in Colab** 徽章
2. 在文件浏览器中新建 `docs/` 文件夹
3. 将 PDF 上传到 `docs/` 文件夹
4. 从上到下运行所有单元格
5. 最后会出现聊天界面

**本地运行（Jupyter/VSCode）：**
1. 先安装依赖：`pip install -r requirements.txt`
2. 在你偏好的环境中打开该 notebook
3. 将 PDF 放到 `docs/` 文件夹
4. 从上到下运行所有单元格
5. 最后会出现聊天界面

### 方案 2：完整 Python 项目（推荐用于开发）

#### 1. 安装依赖

```bash
# Clone the repository
git clone <repo-url>
cd agentic-rag-for-dummies

# Create virtual environment (recommended)
python -m venv venv

# Activate it
# On macOS/Linux:
source venv/bin/activate
# On Windows:
.\venv\Scripts\activate

# Install packages
pip install -r requirements.txt
```

#### 2. 运行应用

```bash
python app.py
```

#### 3. 开始提问

打开本地地址（例如 `http://127.0.0.1:7860`）即可开始聊天。

---

### 方案 3：Docker 部署

> ⚠️ **系统要求**：Docker 部署需要为 Docker 分配**至少 8GB 内存**。Ollama 模型（`qwen3:4b-instruct-2507-q4_K_M`）运行大约需要 3.3GB 内存。

#### 前置条件

- 系统已安装 Docker（[Get Docker](https://docs.docker.com/get-docker/)）
- Docker Desktop 已配置至少 8GB 内存（Settings → Resources → Memory）

#### 1. 构建 Docker 镜像

```bash
docker build -f project/Dockerfile -t agentic-rag .
```

#### 2. 运行容器

```bash
docker run --name rag-assistant -p 7860:7860 agentic-rag
```

> ⚠️ **性能提示**：Docker 部署可能比本地直接运行 Python 慢 20–50%（尤其是 Windows/Mac），主要受虚拟化开销与 I/O 影响。这属于正常现象。开发阶段如需更高性能，建议使用方案 2（完整 Python 项目）。

**可选：启用 GPU 加速**（仅 NVIDIA GPU）：

如果你有 NVIDIA GPU，并已安装 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)：

```bash
docker run --gpus all --name rag-assistant -p 7860:7860 agentic-rag
```

**常用 Docker 命令：**

```bash
# Stop the container
docker stop rag-assistant

# Start an existing container
docker start rag-assistant

# View logs in real-time
docker logs -f rag-assistant

# Remove the container
docker rm rag-assistant

# Remove the container forcefully (if running)
docker rm -f rag-assistant
```

#### 3. 访问应用

容器启动后，若看到：
```
🚀 Launching RAG Assistant...
* Running on local URL:  http://0.0.0.0:7860
```

在浏览器中打开：
```
http://localhost:7860
```

### 示例对话

**带对话记忆：**
```
用户："如何安装 SQL？"
智能体：[基于文档给出安装步骤]

用户："那我该怎么更新它？"
智能体：[理解“它”= SQL，并给出更新步骤]
```

**带问题澄清：**
```
用户："跟我说说那个东西"
智能体："我需要更多信息。你具体想问哪个主题？"

用户："PostgreSQL 的安装流程"
智能体：[检索并给出更具体的回答]
```

---

<a id="troubleshooting"></a>
## 故障排查

| 领域 | 常见问题 | 建议解决方案 |
|------|----------------|------------------|
| **模型选择** | - 回复不遵循指令<br>- 工具（检索/搜索）使用不正确<br>- 上下文理解较弱<br>- 幻觉或聚合不完整 | - 使用更强的 LLM<br>- 推理任务优先选择 7B+ 模型<br>- 本地模型能力不足时可考虑云端模型 |
| **系统提示词行为** | - 未检索文档就直接回答<br>- 问题改写丢失上下文<br>- 聚合阶段引入幻觉 | - 在系统提示词中明确要求检索<br>- 问题改写尽量贴近用户原意<br>- 对聚合输出设置更严格的约束 |
| **检索配置** | - 没检索到相关文档<br>- 无关信息过多 | - 增加召回数量（`k`）或降低相似度阈值以提升召回率<br>- 减小 `k` 或提高阈值以提升精确率 |
| **切块 / 文档拆分** | - 回答缺少上下文、显得碎片化<br>- 检索慢或 embedding 成本高 | - 增大 chunk 与 parent 大小以获得更多上下文<br>- 减小 chunk 以提升速度并降低成本 |
| **温度与一致性** | - 回复不稳定或过于发散<br>- 回复过于死板、重复 | - 将 temperature 设为 `0` 以获得更一致的事实型输出<br>- 做总结/分析时可适当提高 temperature |
| **Embedding 模型质量** | - 语义检索效果差<br>- 在专业领域或多语言文档上表现弱 | - 使用更高质量或领域专用 embedding<br>- 更换 embedding 后重新索引全部文档 |
---

## 许可证

MIT License —— 欢迎用于学习和构建你自己的项目！

---

## 参与贡献

欢迎贡献：请提 Issue 或提交 Pull Request！
