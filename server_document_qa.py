#!/usr/bin/env python3
import sys
import os
import io

# 强制 stdout/stderr 编码为 UTF-8（彻底解决 GBK 问题）
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 将 src 目录加入 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from mcp.server.fastmcp import FastMCP
from src.rag_tool import rag_answer, build_knowledge_base

_knowledge_loaded = False

def ensure_knowledge_loaded():
    global _knowledge_loaded
    if not _knowledge_loaded:
        # 屏蔽 build_knowledge_base 中的所有 print（它会输出 emoji 等）
        old_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w', encoding='utf-8')
        try:
            build_knowledge_base()
        finally:
            sys.stdout = old_stdout
        _knowledge_loaded = True

mcp = FastMCP("Document QA Server")

@mcp.tool()
def document_qa(query: str) -> str:
    """回答关于本地私有文档的问题。"""
    ensure_knowledge_loaded()
    return rag_answer(query)   # 直接返回，不需要额外清理

if __name__ == "__main__":
    mcp.run(transport="stdio")