from langchain_ollama import OllamaLLM
from config_loader import CONFIG  # 新增

LLM_CONFIG = CONFIG["llm"]

def get_local_llm():
    """
    获取本地私有化Qwen2.5-7B 4bit模型实例
    项目所有模块统一调用此函数，方便统一修改参数
    """
    llm = OllamaLLM(
        model=LLM_CONFIG["model_name"],
        temperature=LLM_CONFIG["temperature"],
        num_ctx=LLM_CONFIG["num_ctx"],
        base_url=LLM_CONFIG["ollama_base_url"]
    )
    return llm


# 单文件自测代码，单独运行这个文件时会执行
if __name__ == "__main__":
    llm = get_local_llm()
    response = llm.invoke("请用一句话介绍你自己")
    print("模型回复：", response)