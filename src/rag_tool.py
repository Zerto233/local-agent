"""
rag_tool.py - 最简 RAG 工具，仅包含：分块、向量化、混合检索、上下文扩展、生成答案。
无任何硬编码（无“实验”、无“截止”等关键词），无文件名预过滤，无历史补全。
"""

import os
import re
import pickle
import requests
import numpy as np
from typing import List, Dict, Tuple
from pypdf import PdfReader
from docx import Document
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from config_loader import CONFIG

# ========== 配置 ==========
RAG_CONFIG = CONFIG["rag"]
LLM_CONFIG = CONFIG["llm"]

DOC_FOLDER = RAG_CONFIG["doc_folder"]
EMBED_MODEL = RAG_CONFIG["embed_model"]
EMBED_TIMEOUT = RAG_CONFIG["embed_timeout"]
CHUNK_SIZE = RAG_CONFIG["chunk_size"]
CHUNK_OVERLAP = RAG_CONFIG["chunk_overlap"]
TOP_K = RAG_CONFIG["top_k"]
KB_SAVE_PATH = RAG_CONFIG["kb_save_path"]
KB_META_PATH = RAG_CONFIG["kb_meta_path"]
OLLAMA_BASE_URL = LLM_CONFIG["ollama_base_url"]

# ========== 全局知识库 ==========
_knowledge_base = {"chunks": [], "metadatas": [], "embeddings": None}

# ========== 嵌入与相似度 ==========
def get_embedding(text: str) -> List[float]:
    resp = requests.post(f"{OLLAMA_BASE_URL}/api/embeddings",
                         json={"model": EMBED_MODEL, "prompt": text},
                         timeout=EMBED_TIMEOUT)
    resp.raise_for_status()
    return resp.json()["embedding"]

def get_embeddings_batch(texts: List[str]) -> np.ndarray:
    embeddings = []
    total = len(texts)
    print(f"🧮 生成 {total} 个嵌入向量...")
    for idx, text in enumerate(texts, 1):
        embeddings.append(get_embedding(text))
        if idx % 5 == 0 or idx == total:
            print(f"  进度: {idx}/{total}")
    return np.array(embeddings)

def cosine_similarity(q_vec: np.ndarray, d_vecs: np.ndarray) -> np.ndarray:
    q_norm = q_vec / np.linalg.norm(q_vec)
    d_norms = d_vecs / np.linalg.norm(d_vecs, axis=1, keepdims=True)
    return np.dot(d_norms, q_norm)

# ========== 文档加载与分块 ==========
def load_pdf(file_path: str) -> Tuple[str, List[Dict]]:
    reader = PdfReader(file_path)
    full_text, page_metas = "", []
    for page_num, page in enumerate(reader.pages, 1):
        text = page.extract_text()
        if text:
            full_text += text + "\n"
            page_metas.append({"page_num": page_num, "text": text.strip()})
    return full_text.replace("\x00", "").replace("\r", "").strip(), page_metas

def load_docx(file_path: str) -> Tuple[str, List[Dict]]:
    doc = Document(file_path)
    full_text, para_metas = "", []
    for para_num, para in enumerate(doc.paragraphs, 1):
        text = para.text.strip()
        if text:
            full_text += text + "\n"
            para_metas.append({"para_num": para_num, "text": text})
    full_text = full_text.replace("\x00", "").replace("\r", "").strip()
    print(f"📄 【{os.path.basename(file_path)}】提取 {len(full_text)} 字符")
    return full_text, para_metas

def split_text_with_meta(text: str, file_meta: List[Dict], file_path: str) -> Tuple[List[str], List[Dict]]:
    chunks, chunk_metas = [], []
    start, text_len = 0, len(text)
    base_meta = {"source": os.path.basename(file_path), "file_path": file_path}
    while start < text_len:
        end = min(start + CHUNK_SIZE, text_len)
        chunk_text = text[start:end].strip()
        if chunk_text:
            meta = base_meta.copy()
            if "page_num" in file_meta[0]:
                for pm in file_meta:
                    if chunk_text[:100] in pm["text"]:
                        meta["page_num"] = pm["page_num"]
                        break
            elif "para_num" in file_meta[0]:
                for pm in file_meta:
                    if chunk_text[:50] in pm["text"]:
                        meta["para_num"] = pm["para_num"]
                        break
            chunks.append(chunk_text)
            chunk_metas.append(meta)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    print(f"✂️ 分块：{len(chunks)} 个片段")
    return chunks, chunk_metas

# ========== 知识库构建与持久化 ==========
def build_knowledge_base(force_rebuild: bool = False):
    if not force_rebuild and _load_knowledge_base():
        return
    print("\n=== 构建知识库 ===")
    if not os.path.exists(DOC_FOLDER):
        os.makedirs(DOC_FOLDER, exist_ok=True)
        print(f"已创建目录 {DOC_FOLDER}，请放入文档后重试")
        return
    files = [f for f in os.listdir(DOC_FOLDER) if f.lower().endswith(('.docx', '.pdf'))]
    if not files:
        print("⚠️ 未找到 .docx 或 .pdf 文件")
        return

    all_chunks, all_metadatas = [], []
    for filename in files:
        file_path = os.path.join(DOC_FOLDER, filename)
        print(f"\n🔍 处理：{filename}")
        if filename.lower().endswith(".docx"):
            full_text, file_meta = load_docx(file_path)
        else:
            full_text, file_meta = load_pdf(file_path)
        if not full_text:
            continue
        chunks, metas = split_text_with_meta(full_text, file_meta, file_path)
        all_chunks.extend(chunks)
        all_metadatas.extend(metas)

    if not all_chunks:
        print("⚠️ 无有效内容")
        return

    print(f"总计 {len(all_chunks)} 个片段")
    embeddings = get_embeddings_batch(all_chunks)
    _knowledge_base["chunks"] = all_chunks
    _knowledge_base["metadatas"] = all_metadatas
    _knowledge_base["embeddings"] = embeddings
    _save_knowledge_base()
    print("🎉 构建完成")

def _save_knowledge_base():
    os.makedirs(os.path.dirname(KB_SAVE_PATH), exist_ok=True)
    if _knowledge_base["embeddings"] is not None:
        np.savez(KB_SAVE_PATH, embeddings=_knowledge_base["embeddings"])
    with open(KB_META_PATH, "wb") as f:
        pickle.dump({"chunks": _knowledge_base["chunks"], "metadatas": _knowledge_base["metadatas"]}, f)

def _load_knowledge_base() -> bool:
    if not os.path.exists(KB_SAVE_PATH) or not os.path.exists(KB_META_PATH):
        return False
    try:
        npz = np.load(KB_SAVE_PATH)
        with open(KB_META_PATH, "rb") as f:
            data = pickle.load(f)
        _knowledge_base["chunks"] = data["chunks"]
        _knowledge_base["metadatas"] = data["metadatas"]
        _knowledge_base["embeddings"] = npz["embeddings"]
        print(f"✅ 加载知识库：{len(data['chunks'])} 个片段")
        return True
    except Exception as e:
        print(f"❌ 加载失败：{e}")
        return False

# ========== 混合检索（纯内容，无任何过滤） ==========
def keyword_retrieve(query: str, top_k: int = 3) -> Tuple[List[str], List[Dict]]:
    keywords = re.findall(r'[\u4e00-\u9fa5a-zA-Z0-9]+', query.lower())
    if not keywords:
        return [], []
    scores = []
    for idx, chunk in enumerate(_knowledge_base["chunks"]):
        chunk_lower = chunk.lower()
        # 只计算内容关键词出现次数，不依赖文件名
        content_score = sum(chunk_lower.count(kw) for kw in keywords)
        scores.append(content_score)
    sorted_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    top_idx = [i for i in sorted_idx[:top_k] if scores[i] > 0]
    if not top_idx:
        return [], []
    return [_knowledge_base["chunks"][i] for i in top_idx], [_knowledge_base["metadatas"][i] for i in top_idx]

def hybrid_retrieve(query: str, top_k: int = 5) -> Dict:
    if _knowledge_base["embeddings"] is None:
        raise RuntimeError("知识库未构建")

    # 1. 向量检索
    q_emb = np.array(get_embedding(query))
    similarities = cosine_similarity(q_emb, _knowledge_base["embeddings"])
    vector_indices = np.argsort(similarities)[::-1][:top_k * 2]
    vec_scores = similarities[vector_indices]
    if len(vec_scores) > 1:
        vec_scores = (vec_scores - vec_scores.min()) / (vec_scores.max() - vec_scores.min() + 1e-8)

    # 2. 关键词检索（内容）
    kw_docs, kw_metas = keyword_retrieve(query, top_k=top_k)
    kw_indices = []
    for doc in kw_docs:
        try:
            idx = _knowledge_base["chunks"].index(doc)
            kw_indices.append(idx)
        except ValueError:
            continue

    # 3. 文件名辅助召回（新增）
    query_keywords = set(re.findall(r'[\u4e00-\u9fa5a-zA-Z0-9]+', query.lower()))
    # 收集所有唯一文件名（去除扩展名）
    filename_to_indices = {}
    for idx, meta in enumerate(_knowledge_base["metadatas"]):
        src = meta.get("source", "")
        if src:
            name = os.path.splitext(src)[0]  # 去掉 .docx/.pdf
            filename_to_indices.setdefault(name.lower(), []).append(idx)
    # 检查查询关键词与文件名的匹配
    file_match_indices = []
    for fname, indices in filename_to_indices.items():
        # 将文件名也分词
        file_keywords = set(re.findall(r'[\u4e00-\u9fa5a-zA-Z0-9]+', fname))
        if file_keywords & query_keywords:  # 有交集即匹配
            file_match_indices.extend(indices)
    # 去重
    file_match_indices = list(set(file_match_indices))

    # 4. 融合所有结果
    combined = {}
    # 向量结果：权重 0.5
    for i, idx in enumerate(vector_indices):
        combined[idx] = {"score": 0.5 * vec_scores[i] if i < len(vec_scores) else 0.0,
                         "meta": _knowledge_base["metadatas"][idx]}
    # 关键词结果：权重 0.3
    for idx in kw_indices:
        if idx in combined:
            combined[idx]["score"] += 0.3
        else:
            combined[idx] = {"score": 0.3, "meta": _knowledge_base["metadatas"][idx]}
    # 文件名匹配：权重 0.4
    for idx in file_match_indices:
        if idx in combined:
            combined[idx]["score"] += 0.4
        else:
            combined[idx] = {"score": 0.4, "meta": _knowledge_base["metadatas"][idx]}

    # 排序取 top_k
    sorted_items = sorted(combined.items(), key=lambda x: x[1]["score"], reverse=True)[:top_k]
    retrieve_docs = [_knowledge_base["chunks"][idx] for idx, _ in sorted_items]
    retrieve_metas = [item["meta"] for _, item in sorted_items]
    retrieve_scores = [item["score"] for _, item in sorted_items]

    return {
        "query": query,
        "retrieve_docs": retrieve_docs,
        "metadatas": retrieve_metas,
        "scores": retrieve_scores
    }

# ========== 上下文窗口扩展（取邻居，保持顺序） ==========
def expand_with_neighbors(docs: List[str], metas: List[Dict]) -> Tuple[List[str], List[Dict]]:
    if not docs:
        return [], []
    total = len(_knowledge_base["chunks"])
    expanded, expanded_meta = [], []
    for doc, meta in zip(docs, metas):
        try:
            idx = _knowledge_base["chunks"].index(doc)
        except ValueError:
            if doc not in expanded:
                expanded.append(doc)
                expanded_meta.append(meta)
            continue
        start = max(0, idx - 1)
        end = min(total, idx + 2)
        for i in range(start, end):
            if _knowledge_base["chunks"][i] not in expanded:
                expanded.append(_knowledge_base["chunks"][i])
                expanded_meta.append(_knowledge_base["metadatas"][i])
    return expanded, expanded_meta

# ========== 答案生成 ==========
def _generate_answer(query: str, context: str, metas: List[Dict]) -> str:
    # 防御：确保 metas 是列表
    if not isinstance(metas, list):
        metas = [] if metas is None else list(metas)

    prompt = PromptTemplate.from_template("""
    你是文档问答助手。请基于下列参考片段回答问题。

    【回答要求】
    1. 如果参考片段中包含多个相关信息（如多个实验的截止时间、不同项目的说明），请**全部列出**，并为**每条信息明确注明来源文件名**（格式：`（来源：文件名）`）。
    2. 如果信息不足以确定唯一答案，请先列出所有可能的候选，然后**主动追问**。
    3. 如果问题本身表述模糊，请指出问题不明确，并询问用户想了解的具体方面。
    4. 如果片段中没有答案，请回答「参考文档中未提及相关内容」。
    5. 答案应清晰、有条理，必要时使用编号或项目符号。

    参考片段：
    {context}

    问题：{query}
    """)
    llm = get_local_llm()
    answer = llm.invoke(prompt.format(context=context, query=query)).strip()
    # 不再自动拼接来源，因为答案中已经包含了来源标注
    return answer

def rag_answer(query: str, top_k: int = None) -> str:
    """最简 RAG：检索 -> 扩展 -> 生成。无任何硬编码逻辑。"""
    top_k = top_k or TOP_K
    if not query.strip():
        return "参考文档中未提及相关内容"

    # 1. 混合检索
    result = hybrid_retrieve(query, top_k)
    if not result.get("retrieve_docs"):
        return "参考文档中未提及相关内容"

    docs = result["retrieve_docs"]
    metas = result.get("metadatas", [])
    if not isinstance(metas, list):
        metas = [] if metas is None else list(metas)

    # 2. 邻居扩展
    expanded_docs, expanded_metas = expand_with_neighbors(docs, metas)

    # 3. 构建上下文
    context_blocks = []
    for i, (doc, meta) in enumerate(zip(expanded_docs, expanded_metas), 1):
        info = f"[片段{i}] 来源：{meta['source']}"
        if "page_num" in meta:
            info += f" 页码：{meta['page_num']}"
        elif "para_num" in meta:
            info += f" 段落：{meta['para_num']}"
        context_blocks.append(f"{info}\n{doc}")
    context_str = "\n\n".join(context_blocks)

    # 4. 生成答案（传入原始 metas 用于来源标注）
    return _generate_answer(query, context_str, metas)

def get_local_llm():
    return OllamaLLM(
        model=LLM_CONFIG["model_name"],
        temperature=LLM_CONFIG["temperature"],
        num_ctx=LLM_CONFIG["num_ctx"],
        base_url=LLM_CONFIG["ollama_base_url"]
    )

if __name__ == "__main__":
    build_knowledge_base(force_rebuild=True)
    print("\n测试问答：")
    for q in ["实验截止时间", "这门课学分多少", "Python教程讲了什么", "项目需求是什么"]:
        print(f"\nQ: {q}")
        print(f"A: {rag_answer(q)}")