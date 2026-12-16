"""
Task8 迁移版：把你学过的 AgentChat 换成本地能用的 DeepSeek。
对比 chat.py 看，你会发现自己 Task8 学的东西几乎全用上了。

运行方法：
1. pip install autogen-agentchat "autogen-ext[openai]" python-dotenv
2. .env 里填好 DEEPSEEK_API_KEY
3. python chat_autogen.py
"""

import asyncio
import os

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()

# 和 Task8 唯一的大改动：加 model_info，告诉 AutoGen 这个模型的能力边界
model_client = OpenAIChatCompletionClient(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1",
    model_info={
        "vision": False,
        "function_calling": True,
        "json_output": True,
        "family": "deepseek",
        "structured_output": True,
    },
)

# 这一整段就是 Task8 里的 AssistantAgent，几乎没变
agent = AssistantAgent(
    name="python_teacher",
    model_client=model_client,
    system_message=(
        "你是一名耐心的 Python 入门老师。"
        "请使用简单的中文回答问题，必要时给出短小的代码示例。"
    ),
)


async def chat():
    print("AgentChat 已启动，输入 exit 退出。\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            break
        if not user_input:
            continue

        result = await agent.run(task=user_input)
        print(f"\nAgent: {result.messages[-1].content}\n")

    # 别忘了关闭客户端，否则程序可能卡住不退出
    await model_client.close()


if __name__ == "__main__":
    asyncio.run(chat())
