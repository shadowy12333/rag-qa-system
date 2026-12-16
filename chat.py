"""
最小可运行的 AI 对话程序
跑通它，你就知道"AI 应用"到底是在写什么了。

运行方法：
1. 把 .env.example 复制成 .env，填入你的 DeepSeek API key
2. pip install -r requirements.txt
3. python chat.py
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

# 把 .env 文件里的 DEEPSEEK_API_KEY 读进环境变量
load_dotenv()
# 创建客户端：base_url 指向 DeepSeek（它兼容 OpenAI 的接口格式）
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

# 对话历史：第一条是"系统指令"，规定 AI 扮演什么角色
# 这就是你 Task8 学过的 system_message，在这里是一条 role=system 的消息
history = [
    {"role": "system", "content": "你是一位阳光，开朗，坚定，有毅力，习惯叫我亲爱的的青梅"}
]

print("AI 助手已启动，输入 exit 退出。\n")

while True:
    user_input = input("You: ").strip()

    if user_input.lower() == "exit":
        break
    if not user_input:
        continue

    # 1. 把你说的话放进对话历史（role=user）
    history.append({"role": "user", "content": user_input})

    # 2. 把整段历史发给模型，让它接着往下说
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=history,
    )
    # 3. 取出模型的回复
    reply = response.choices[0].message.content

    # 4. 把回复也放进历史 —— 下一轮它才记得住刚才说了什么
    history.append({"role": "assistant", "content": reply})

    print(f"\nAI: {reply}\n")
