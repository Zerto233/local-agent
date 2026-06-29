import json
import re
from typing import List, Dict
from config_loader import CONFIG  # 新增
from llm_client import get_local_llm
from rag_tool import build_knowledge_base, rag_answer
from code_runner import execute_python_code

# ========== 读取配置 ==========
AGENT_CONFIG = CONFIG["agent"]
MAX_STEPS = AGENT_CONFIG["max_steps"]
MAX_HISTORY_TURNS = AGENT_CONFIG["max_history_turns"]

# ========== 1. 工具注册中心 ==========
# 所有可用工具都在这里注册，包含工具描述和执行函数
TOOLS = {
    "document_qa": {
        "description": "私有文档问答工具。当用户询问课程信息、实验要求、项目需求、会议内容、助教答疑等文档内的知识时，调用此工具检索本地文档并获取准确答案。输入参数：query（用户的问题字符串）",
        # 重写 execute 函数，增加历史兜底逻辑
        "execute": lambda query: _document_qa_with_history(query)
    },
    # python_code_runner 保持不变
    "python_code_runner": {
        "description": "Python代码沙箱执行工具。用于数值计算、数学运算、简单代码逻辑验证。输入为完整可运行的Python代码，最终结果会自动打印输出。仅允许使用math、random、datetime、json、re、string、collections标准安全模块。",
        "execute": lambda code: execute_python_code(code)["output"]
    }
}


def _document_qa_with_history(query: str) -> str:
    """带历史兜底的文档问答：检索无结果时检查历史对话 + 显示来源标注"""
    # 1. 先执行原有的 rag_answer（内部已拼接来源标注）
    rag_result = rag_answer(query)

    # 2. 如果返回“未提及”，检查是否需要引导用户补充编号
    if "参考文档中未提及相关内容" in rag_result:
        # 先判断当前查询是否已经包含具体实验编号
        has_exact_id = bool(re.search(r"实验[一二三四五六七八九十\d]+", query))

        # 只有当没有具体编号、且历史有实验主题时，才引导补充
        if not has_exact_id:
            global global_history
            has_experiment_topic = False
            if global_history:
                for msg in global_history:
                    if "实验" in msg.get("content", ""):
                        has_experiment_topic = True
                        break
            if has_experiment_topic:
                return "参考文档中未提及相关内容，请补充具体实验编号（如实验三、实验五）后重新提问。"

        # 有具体编号但没查到，直接返回原结果，不做多余引导
        return rag_result

    # 3. 有结果时，保留rag_answer中的来源标注并返回
    return rag_result


def get_tool_list_prompt() -> str:
    """生成工具列表描述，拼接到提示词里给大模型看"""
    lines = []
    for idx, (tool_name, tool_info) in enumerate(TOOLS.items(), 1):
        lines.append(f"{idx}. 工具名称：{tool_name}")
        lines.append(f"   工具说明：{tool_info['description']}")
    return "\n".join(lines)

def trim_history(history: List[Dict], max_turns: int = None) -> List[Dict]:
    """
    裁剪对话历史，保留系统提示 + 最近N轮交互
    max_turns：保留的最大消息条数（不含system），默认10条约对应5轮问答
    """
    max_turns = max_turns or MAX_HISTORY_TURNS
    if len(history) <= max_turns + 1:  # +1 是system消息
        return history
    # 永远保留第一条system消息
    system_msg = history[0]
    # 取后面最近的max_turns条消息
    recent_msgs = history[-(max_turns):]
    return [system_msg] + recent_msgs


def complete_query_with_history(query: str, history: List[Dict]) -> str:
    """
    仅当当前问题包含明确指代词（它、这个、那个等）时，
    才从历史中提取最近的主题补全；否则直接返回原问题。
    """
    if not history or len(history) <= 1:
        return query

    # 检测是否包含指代词（中文常见代词）
    pronouns = ["它", "这个", "那个", "该", "其", "这", "那"]
    has_pronoun = any(p in query for p in pronouns)

    # 如果没有代词，则默认用户已经说清楚了，不补全
    if not has_pronoun:
        return query

    # 从历史中提取最近的非空主题（如文件名、实验编号等）
    # 这里简化为提取所有“实验X”或文件名关键词，但更通用的做法是提取所有名词短语，
    # 为了保持简单，我们仍然沿用之前的正则，但只匹配“实验”和“课程”
    topic_patterns = [r"实验[一二三四五六七八九十\d]+", r"课程[一二三四五六七八九十\d]+"]
    last_topic = ""
    for msg in reversed(history):
        if msg["role"] not in ["user", "assistant"]:
            continue
        content = msg["content"]
        for pattern in topic_patterns:
            matches = re.findall(pattern, content)
            if matches:
                last_topic = matches[-1]
                break
        if last_topic:
            break

    if last_topic:
        return f"{last_topic}{query}"
    return query

# ========== 2. ReAct 提示词模板 ==========
# 进阶：修改 REACT_SYSTEM_PROMPT，强化上下文利用
REACT_SYSTEM_PROMPT = """
你是一个本地智能助手，严格遵守以下所有规则。

【可用工具及适用范围】
{tool_list}

【绝对规则，违反则结果无效】
0.  「观察」只能由系统返回，你绝对不可以自己写「观察：」开头的内容，写完「行动+输入」就立刻停止输出，等待系统返回。
1.  首先回顾历史对话，确认当前问题是否可通过历史答案直接回答，仅当历史无相关信息时才调用工具。
2.  通用常识、定义类问题可以直接回答；以下场景**必须调用 document_qa 工具，绝对禁止直接回答**：
    - 所有和课程、实验、作业、考核、评分、提交、截止日期相关的问题
    - 所有和项目需求、里程碑、技术方案相关的问题
    - 所有和会议纪要、助教答疑相关的问题
    无论问题多简短、多口语化，只要属于上述场景，就必须调用工具。
3.  调用 python_code_runner 时，输入完整Python代码，工具会自动输出结果。
4.  「观察」是工具返回的真实结果，你绝对不可以自己编造观察内容，绝对不可以在没有工具结果时自己计算答案。
5.  如果工具返回出错、无输出、结果不对，你必须修正代码/参数后重新调用工具，直到拿到正确结果，绝对不能自己瞎编答案。
6.  每次只能调用一个工具，调用格式严格如下，写完就停止，等待系统返回观察：
    行动：工具名称
    输入：参数内容
7.  最终答案必须以「最终答案：」开头。
8.  无论是否调用工具，给出最终结论时都必须以「最终答案：」开头，不要额外加多余的说明和客套话。
9.  处理追问时，必须将历史对话中的关键信息融入工具调用的输入中。
10. 当用户问题没有明确主语时，不要假设或补全。如果问题指代不明，应调用工具后根据文档内容回答，或主动追问。
11. 当「观察」是 document_qa 或 python_code_runner 的返回结果时，你应当直接生成「最终答案：」并结束，不要再次调用工具或重新计算。

【正确调用示例】
用户：计算1到10的和
你：
思考：这是数学计算，调用代码执行工具。
行动：python_code_runner
输入：
print(sum(range(1, 11)))

（系统自动返回观察，你不需要写）
观察：代码执行成功，输出结果：
55

你：
最终答案：1到10的和是55。

现在开始对话。
"""

# ========== 3. 解析模型输出，提取工具调用 ==========
def parse_action(response: str) -> Dict:
    response = response.strip()

    # 1. 优先检查是否包含“行动：”+“输入：” → 工具调用
    if "行动：" in response and "输入：" in response:
        try:
            after_action = response.split("行动：")[1]
            tool_name = after_action.split("\n")[0].strip().strip('"').strip("'")
            after_input = response.split("输入：")[1]
            stop_markers = ["观察：", "思考：", "最终答案：", "最终回答：", "你："]
            input_end = len(after_input)
            for marker in stop_markers:
                if marker in after_input:
                    idx = after_input.find(marker)
                    if idx < input_end:
                        input_end = idx
            tool_input = after_input[:input_end].strip()
            if tool_name in TOOLS:
                return {"type": "action", "tool": tool_name, "input": tool_input}
        except Exception as e:
            print(f"⚠️ 工具调用解析失败：{e}")

    # 2. 然后检查是否有最终答案标记（优先级高于自编观察）
    answer_markers = ["最终答案：", "最终回答：", "答案："]
    for marker in answer_markers:
        if marker in response:
            answer = response.split(marker)[-1].strip()
            return {"type": "answer", "content": answer}

    # 3. 如果响应以“观察：”开头且没有“最终答案”，视为自编观察 → 返回未提及
    if response.startswith("观察："):
        return {"type": "answer", "content": "参考文档中未提及相关内容。"}

    # 4. 兜底：既无行动也无答案，直接当作答案返回（但清理可能的套话）
    clean_resp = response
    prefix_patterns = ["这是一个", "根据常识", "思考：", "这个问题"]
    for prefix in prefix_patterns:
        if clean_resp.startswith(prefix):
            newline_idx = clean_resp.find("\n\n")
            if newline_idx != -1:
                clean_resp = clean_resp[newline_idx:].strip()
            break
    return {"type": "answer", "content": clean_resp}

# ========== 4. ReAct 推理主循环 ==========
def agent_run(user_query: str, history: List[Dict] = None, max_steps: int = None) -> tuple[str, List[Dict]]:
    """
    Agent 主入口：接收用户问题，基于历史对话执行多轮推理，返回最终答案和更新后的历史
    返回：(最终答案, 更新后的对话历史)
    """
    max_steps = max_steps or MAX_STEPS
    llm = get_local_llm()
    tool_list_str = get_tool_list_prompt()

    # 若历史为空，则初始化（仅首次执行）
    if not history:
        history = [
            {"role": "system", "content": REACT_SYSTEM_PROMPT.format(tool_list=tool_list_str)}
        ]
    # 将当前用户问题加入历史（先补全上下文）
    completed_query = complete_query_with_history(user_query, history)
    history.append({"role": "user", "content": completed_query})

    for step in range(max_steps):
        # 拼接历史为提示词
        prompt = ""
        for msg in history:
            if msg["role"] == "system":
                prompt += msg["content"] + "\n\n"
            elif msg["role"] == "user":
                prompt += f"用户：{msg['content']}\n"
            elif msg["role"] == "assistant":
                prompt += f"你：{msg['content']}\n"
            elif msg["role"] == "observation":
                prompt += f"观察：{msg['content']}\n"

        # 调用大模型
        response = llm.invoke(prompt).strip()
        print(f"\n🤖 第 {step + 1} 轮推理：\n{response}\n")

        # 解析输出
        parse_result = parse_action(response)
        if parse_result["type"] == "answer":
            answer_content = parse_result["content"]
            # 无效答案校验：出现套话关键词，强制调用一次文档工具
            invalid_keywords = ["参考文档", "咨询助教", "请查看", "指导文档", "相关内容", "指定地点"]
            is_invalid = any(kw in answer_content for kw in invalid_keywords)

            if is_invalid and step == 0:
                # 第一轮就返回无效套话，强制调用document_qa重试
                print("⚠️ 检测到无效套话回答，强制调用文档工具重试")
                tool_input = complete_query_with_history(user_query, history)
                tool_result = TOOLS["document_qa"]["execute"](tool_input)
                print(f"🔧 强制调用工具：document_qa，参数：{tool_input}")
                print(f"📋 工具返回结果：{tool_result}")
                # 新增：如果工具返回未提及，且问题包含“实验”但无编号 → 引导补充
                if "参考文档中未提及相关内容" in tool_result and "实验" in tool_input and not re.search(r"实验[一二三四五六七八九十\d]+", tool_input):
                    tool_result = "参考文档中未提及相关内容，请补充具体实验编号（如实验三、实验五）后重新提问。"
                history.append({"role": "observation", "content": tool_result})
                continue  # 进入下一轮推理，基于真实结果生成答案

            # 正常答案，返回
            history.append({"role": "assistant", "content": response})
            return parse_result["content"], history
        elif parse_result["type"] == "action":
            # 调用工具
            tool_name = parse_result["tool"]
            tool_input = parse_result["input"]
            print(f"🔧 调用工具：{tool_name}，参数：{tool_input}")

            # 新增：如果是 document_qa 工具，融合历史对话到查询中
            if tool_name == "document_qa":
                # 提取历史中和当前问题相关的上下文（用户+助手的实验三相关对话）
                context_history = []
                for msg in history:
                    if msg["role"] in ["user", "assistant"] and "实验" in msg["content"]:
                        context_history.append(msg["content"])
                # 拼接上下文到查询中
                if context_history:
                    tool_input = f"【上下文】{' | '.join(context_history)} 【当前问题】{tool_input}"

            tool_result = TOOLS[tool_name]["execute"](tool_input)
            print(f"📋 工具返回结果：{tool_result}")

            # 如果工具是 document_qa 且返回结果不含“未提及”，直接作为最终答案
            if tool_name == "document_qa" and "参考文档中未提及相关内容" not in tool_result:
                history.append({"role": "assistant", "content": tool_result})
                return tool_result, history

            # 新增：如果工具是 python_code_runner 且执行成功，直接作为最终答案
            if tool_name == "python_code_runner" and tool_result.startswith("代码执行成功"):
                history.append({"role": "assistant", "content": tool_result})
                return tool_result, history

            # 对于 python_code_runner，无论结果如何，直接返回工具原始输出（不再进入下一轮）
            if tool_name == "python_code_runner":
                history.append({"role": "assistant", "content": tool_result})
                return tool_result, history

            # 否则，继续放入 observation 并进入下一轮
            history.append({"role": "observation", "content": tool_result})
            history.append({"role": "assistant", "content": response})

    # 超过最大步数
    history.append({"role": "assistant", "content": "推理次数超限，未能得到最终答案。"})
    return "推理次数超限，未能得到最终答案。", history

def init_agent():
    """Agent 全局初始化：仅在程序启动时执行1次，构建知识库、预热资源"""
    print("=" * 60)
    print("🚀 正在初始化本地私有化 Agent...")
    print("-" * 60)

    # 1. 构建知识库（读取文档+生成向量）
    build_knowledge_base()

    # 2. 预热大模型，避免首次回答卡顿
    print("\n⏳ 预热大模型中...")
    llm = get_local_llm()
    llm.invoke("你好")
    print("✅ 大模型预热完成")

    print("-" * 60)
    print("🎉 Agent 初始化完成！")
    print("💡 功能说明：支持私有文档问答、Python代码计算、常识问答")
    print("💡 退出对话：输入 exit / quit / q")
    print("=" * 60 + "\n")


def chat_loop():
    """交互式对话主循环：带全局对话历史"""
    # 初始化全局历史（首次为空，agent_run会自动补system）
    global global_history
    global_history = None

    while True:
        try:
            user_input = input("\n🧑 用户：").strip()
        except KeyboardInterrupt:
            print("\n\n👋 已退出对话，再见！")
            break

        # 处理系统指令
        if user_input.lower() in {"exit", "quit", "q", "/exit", "/q"}:
            print("\n👋 已退出对话，再见！")
            break
        if user_input.lower() in {"/clear", "/reset"}:
            global_history = None
            print("🔄 已清空对话历史，开启新会话")
            continue
        if not user_input:
            print("🤖 助手：请输入您的问题~")
            continue

        print("🤖 助手思考中...\n")
        try:
            answer, global_history = agent_run(user_input, global_history)
            # 裁剪历史，控制长度
            global_history = trim_history(global_history)
            print(f"\n✅ 最终答案：{answer}")
        except Exception as e:
            print(f"❌ 回答出错：{str(e)}")
            print("💡 请换一种问法重试，或检查本地服务是否正常运行")

# ========== 程序入口 ==========
if __name__ == "__main__":
    # 1. 全局初始化（仅1次）
    init_agent()
    # 2. 进入交互式对话
    chat_loop()