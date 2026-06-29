import re
import os
import sys
import subprocess
from config_loader import CONFIG  # 新增

# ========== 安全配置（从配置文件读取） ==========
CODE_RUNNER_CONFIG = CONFIG["code_runner"]
SAFE_MODULES = set(CODE_RUNNER_CONFIG["safe_modules"])
CODE_WORK_DIR = CODE_RUNNER_CONFIG["work_dir"]
DANGEROUS_PATTERNS = CODE_RUNNER_CONFIG["dangerous_patterns"]
DEFAULT_TIMEOUT = CODE_RUNNER_CONFIG["timeout"]


def check_code_safety(code: str) -> tuple[bool, str]:
    """
    静态代码安全校验：检测非法模块导入、危险函数/操作
    返回：(是否安全, 提示信息)
    """
    # ---------------------- 第一步：检测非法模块导入 ----------------------
    # 匹配 import 语句（两种格式：import xxx / from xxx import xxx）
    import_patterns = [
        re.compile(r"^\s*import\s+(\w+)", re.MULTILINE),  # import xxx
        re.compile(r"^\s*from\s+(\w+)\s+import", re.MULTILINE)  # from xxx import xxx
    ]
    imported_modules = set()
    for pattern in import_patterns:
        matches = pattern.findall(code)
        imported_modules.update(matches)

    # 检查是否导入了非安全模块
    unsafe_modules = imported_modules - SAFE_MODULES
    if unsafe_modules:
        return False, f"禁止导入危险模块：{', '.join(unsafe_modules)}（仅允许：{', '.join(SAFE_MODULES)}）"

    # ---------------------- 第二步：检测危险函数/操作 ----------------------
    for dangerous_pattern in DANGEROUS_PATTERNS:
        if re.search(dangerous_pattern, code, re.IGNORECASE):
            return False, f"代码包含危险操作：{dangerous_pattern.strip()}"

    # ---------------------- 第三步：基础语法校验（可选） ----------------------
    try:
        compile(code, "<string>", "exec")  # 编译代码，检测语法错误（提前拦截无效代码）
    except SyntaxError as e:
        return False, f"代码语法错误：{e.msg}（行号：{e.lineno}）"

    # 所有校验通过
    return True, "代码安全校验通过"


def clean_code(code: str) -> str:
    """清洗代码，去除所有Markdown代码块标记，提取纯代码内容"""
    code = code.strip()
    lines = code.split("\n")
    cleaned_lines = []

    in_code_block = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        cleaned_lines.append(line)

    # 如果全程没进入代码块，说明本身就是纯代码，原样返回
    return "\n".join(cleaned_lines).strip()


def auto_append_print(code: str) -> str:
    """
    智能补全print：如果代码最后一行是结果变量/表达式，自动用print包裹
    保证代码执行后一定有输出，兜底模型忘写print的问题
    """
    lines = code.strip().split("\n")
    # 从后往前找第一个非空、非注释的有效行
    last_valid_idx = -1
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i].strip()
        if line and not line.startswith("#"):
            last_valid_idx = i
            break

    if last_valid_idx == -1:
        return code

    last_line = lines[last_valid_idx].strip()

    # 判断是否需要补print：排除赋值、导入、控制语句、已有print的情况
    skip_keywords = ["=", "import ", "def ", "if ", "for ", "while ", "print(", "return", "class "]
    need_append = True
    for kw in skip_keywords:
        if kw in last_line:
            need_append = False
            break

    if need_append:
        # 用print包裹最后一行
        lines[last_valid_idx] = f"print({last_line})"

    return "\n".join(lines)


def auto_import_common_modules(code: str) -> str:
    """
    自动补全常用安全模块的导入，兜底模型忘写import的问题
    检测到代码使用了对应模块函数但没导入时，自动在开头补上
    """
    # 常用安全模块 + 检测关键词
    module_keywords = {
        "math": ["math.", "sqrt(", "factorial(", "pow(", "math.pi"],
        "random": ["random.", "randint(", "choice(", "random()"],
        "datetime": ["datetime."],
        "json": ["json."],
        "re": ["re."],
        "collections": ["collections."]
    }

    lines = code.split("\n")
    existing_imports = set()
    # 统计已导入的模块
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("import "):
            mod = stripped.split("import ")[1].split()[0].strip()
            existing_imports.add(mod)
        elif stripped.startswith("from "):
            mod = stripped.split("from ")[1].split()[0].strip()
            existing_imports.add(mod)

    # 检查需要补的模块
    need_import = []
    for mod, keywords in module_keywords.items():
        if mod in existing_imports:
            continue
        for kw in keywords:
            if kw in code:
                need_import.append(mod)
                break

    if not need_import:
        return code

    # 在代码最开头补上import语句
    import_lines = [f"import {mod}" for mod in need_import]
    return "\n".join(import_lines) + "\n" + code


def run_code_isolated(code: str, timeout: int = None) -> dict:
    """
    在独立Python子进程中运行代码，进程级隔离 + 超时控制
    返回：执行结果字典，包含状态、标准输出、错误信息
    """
    timeout = timeout or DEFAULT_TIMEOUT
    # 确保工作目录存在
    os.makedirs(CODE_WORK_DIR, exist_ok=True)
    # 复用当前虚拟环境的Python解释器，保证依赖一致
    python_exe = sys.executable

    try:
        # 启动独立子进程，捕获输出和错误，限制工作目录
        proc = subprocess.run(
            [python_exe, "-c", code],
            cwd=CODE_WORK_DIR,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={"PATH": os.environ.get("PATH", "")}  # 最小化环境变量，降低风险
        )

        return {
            "status": "success" if proc.returncode == 0 else "error",
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
            "return_code": proc.returncode
        }

    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "stdout": "",
            "stderr": f"执行超时：代码运行超过 {timeout} 秒，已强制终止",
            "return_code": -1
        }
    except Exception as e:
        return {
            "status": "error",
            "stdout": "",
            "stderr": f"进程启动失败：{str(e)}",
            "return_code": -2
        }


def execute_python_code(code: str, timeout: int = None) -> dict:
    """Python代码执行工具 统一对外入口"""
    timeout = timeout or DEFAULT_TIMEOUT
    # 1. 清洗Markdown标记
    code = clean_code(code)
    # 2. 自动补全常用模块导入
    code = auto_import_common_modules(code)
    # 3. 自动补全print，兜底无输出问题
    code = auto_append_print(code)

    # 后面的安全校验、执行逻辑保持不变
    is_safe, msg = check_code_safety(code)
    if not is_safe:
        return {"status": "error", "output": f"安全校验不通过：{msg}"}

    run_result = run_code_isolated(code, timeout)

    if run_result["status"] == "success":
        output = run_result["stdout"].strip()
        if output:
            return {"status": "success", "output": f"代码执行成功，输出结果：\n{output}"}
        else:
            return {"status": "warning", "output": "代码执行成功但无输出，请修正代码确保用print()输出结果，重新调用"}
    elif run_result["status"] == "timeout":
        return {"status": "timeout", "output": run_result["stderr"]}
    else:
        return {"status": "error", "output": f"代码执行出错，请修正后重新调用：\n{run_result['stderr']}"}


# ========== 单文件自测 ==========
if __name__ == "__main__":
    print("=" * 50)
    print("测试1：正常计算代码执行")
    code1 = """
import math
# 计算 1 到 100 的和，再开平方
total = sum(range(1, 101))
result = math.sqrt(total)
print(f"1到100的和：{total}")
print(f"开平方结果：{result:.4f}")
"""
    res1 = execute_python_code(code1)
    print(f"执行状态：{res1['status']}")
    print(f"输出内容：\n{res1['output']}")

    print("\n" + "=" * 50)
    print("测试2：危险代码安全拦截")
    code2 = """
import os
os.system("shutdown /s /t 100")
"""
    res2 = execute_python_code(code2)
    print(f"执行状态：{res2['status']}")
    print(f"输出内容：{res2['output']}")

    print("\n" + "=" * 50)
    print("测试3：死循环超时控制")
    code3 = """
while True:
    pass
"""
    res3 = execute_python_code(code3, timeout=2)
    print(f"执行状态：{res3['status']}")
    print(f"输出内容：{res3['output']}")