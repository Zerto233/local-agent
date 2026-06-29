- # 🧠 Local Agent · 本地私有化智能助手

  [![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
  [![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5--7B-green.svg)](https://ollama.com)
  [![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

  > 基于 Ollama + Qwen2.5-7B 的完全离线智能 Agent 系统，手动实现 ReAct 架构与 Function Call 机制，支持私有文档问答（RAG）与安全代码执行。

  ## 📌 项目概述

  本项目是一个**完全本地私有化、可离线运行**的智能 Agent 系统，无需任何云端 API。它基于 Qwen2.5-7B 量化模型运行，通过自建的 ReAct Agent 框架实现工具调度，核心能力包括：

  - 📚 **私有文档问答（RAG）**：支持 PDF/Word 文档的智能检索与问答，自动标注信息来源。
  - 🔒 **Python 代码执行沙箱**：安全隔离的代码执行环境，支持数学计算与逻辑验证，自动拦截危险操作。
  - 🔌 **MCP 标准化接口**：已封装 `document_qa` 为 MCP Server，未来可无缝扩展更多标准化工具。

  ## 

## ✨ 核心特性

| 特性           | 说明                                                         |
| -------------- | ------------------------------------------------------------ |
| **完全离线**   | 基于 Ollama 部署 Qwen2.5-7B，所有推理与嵌入生成均在本地完成  |
| **自建 ReAct** | 不依赖 LangChain，手写工具注册、意图解析、多轮推理循环       |
| **混合检索**   | 向量语义检索（0.5）+ 关键词精确匹配（0.3）+ 文件名辅助召回（0.4） |
| **上下文增强** | 自动取命中片段前后邻居，保证答案完整性                       |
| **安全沙箱**   | 模块白名单 + 危险函数拦截 + 子进程隔离 + 5秒超时             |
| **来源可溯**   | LLM 在答案中自动标注来源文件名，确保信息可追溯               |
| **MCP 就绪**   | 已完成 `document_qa` 的 MCP Server 封装，支持标准化工具调用  |

## 📂 项目结构

```
AgentProject/
├── src/
│ ├── agent.py # Agent 调度核心（ReAct 循环）
│ ├── rag_tool.py # RAG 引擎（检索 + 生成）
│ ├── code_runner.py # 代码执行沙箱
│ ├── llm_client.py # LLM 客户端封装
│ └── config_loader.py # 配置加载器
├── data/
│ └── docs/ # 文档数据集（8 个 Word 文档）
│ ├── doc1_课程说明.docx
│ ├── doc2_实验三手册.docx
│ └── ... (共 8 个文件)
├── server_document_qa.py # MCP Server 封装
├── config.yaml # 全局配置文件
├── 测试用例准备.md # 完整测试用例（18 个场景）
├── requirements.txt # Python 依赖清单
└── README.md # 项目说明
```



## 🚀 快速开始

### 1. 安装 Ollama 并拉取模型

```bash
# 安装 Ollama（Windows/macOS/Linux）
# 官网下载：https://ollama.com/download

# 拉取模型
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text
```

### 2. 克隆项目并安装依赖

```bash
git clone https://github.com/你的用户名/AgentProject.git
cd AgentProject

# 创建虚拟环境（推荐）
python -m venv agent_env
source agent_env/bin/activate  # Windows: agent_env\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 3. 配置文档目录

将你的 PDF/Word 文档放入 `data/docs/` 目录，系统启动时会自动读取、分块并生成向量索引。

### 4. 运行 Agent

```bash
python src/agent.py
```

首次运行会自动构建知识库（约需 1-2 分钟，取决于文档数量），之后启动即加载，无需重复构建。

## 🎯 使用示例

```text
🧑 用户：有什么实验
🤖 助手：当前课程有实验三（Python文件与异常处理）和实验五（多Skill集成）。
         实验三截止日期为第12周周五23:59（来源：doc2_实验三手册.docx）。

🧑 用户：计算 12345 * 67890
🤖 助手：838102050

🧑 用户：1 / 0
🤖 助手：代码执行出错：ZeroDivisionError: division by zero

🧑 用户：《人工智能导论》这门课的期末考试占比多少？
🤖 助手：50%（来源：doc1_课程说明.docx）
```

## ⚙️ 配置说明

`config.yaml` 核心配置项：

```yaml
llm:
  model_name: "qwen2.5:7b-instruct"
  temperature: 0.1              # 低温度，保证回答准确性
  num_ctx: 4096

rag:
  chunk_size: 400               # 文档分块大小
  chunk_overlap: 80             # 分块重叠长度
  top_k: 8                      # 检索 TOP-K 数量

code_runner:
  timeout: 5                    # 代码执行超时（秒）
  safe_modules: ["math", "random", "datetime", ...]

agent:
  max_steps: 5                  # 最大推理步数
  max_history_turns: 10         # 对话历史保留轮数
```

## 🧪 测试

项目包含 **18 个覆盖完整功能的测试用例**：

- **D1-D10**：纯文档问答（RAG 检索 + 生成）
- **C1-C4**：纯代码执行（数学计算、时间生成、安全拦截）
- **M1-M4**：混合任务（文档检索 + 代码执行协同）

详细测试用例见 `测试用例准备.md`。

## 🔌 MCP 标准化演进

本项目已开始向 MCP（Model Context Protocol）标准迁移：

- ✅ `document_qa` 已封装为 MCP Server（`server_document_qa.py`）
- ✅ 通过 MCP Inspector 验证通过
- ⬜ 计划将 `python_code_runner` 也封装为 MCP Server
- ⬜ 计划将 `agent.py` 改造为 MCP Host

使用 MCP Inspector 测试 Server：

```bash
mcp dev server_document_qa.py
```

## 📊 技术栈

| 组件       | 技术                         | 版本         |
| :--------- | :--------------------------- | :----------- |
| 大语言模型 | Qwen2.5-7B-Instruct (Ollama) | 量化 Q4_0    |
| 嵌入模型   | nomic-embed-text (Ollama)    | -            |
| 编程语言   | Python                       | 3.12         |
| 向量计算   | NumPy                        | 1.26.4       |
| 文档解析   | pypdf, python-docx           | 4.0.0, 1.1.0 |
| Agent 框架 | 自建 ReAct                   | -            |
| MCP 协议   | mcp[cli]                     | 1.28.1       |

## 🔮 未来规划

- 将 `python_code_runner` 封装为 MCP Server
- 改造 `agent.py` 为 MCP Host，实现动态工具发现
- 引入 FAISS 加速大规模向量检索
- 开发 Web UI，提供更友好的交互界面
- 支持更多文档格式（.txt, .md）
- 集成 HyDE 技术提升检索召回率

## 👨‍💻 作者

- **周艳兴** - 广东药科大学 计算机科学与技术（外包）23（2）班

## 📄 许可证

本项目仅供学习交流使用，如需商用请联系作者。

------

**⭐ 如果这个项目对你有帮助，欢迎 Star 支持！**