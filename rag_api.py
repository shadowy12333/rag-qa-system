"""
RAG 接 FastAPI：返回答案 + 引用来源（可追溯性）。

运行：uvicorn rag_api:app --reload --port 8002
测试：浏览器打开 http://127.0.0.1:8002/docs，在 /ask 里 Try it out
"""

from fastapi import FastAPI
# 复用 rag.py 里已经写好的函数：切好的文档块、检索函数、DeepSeek 客户端
# import 时会打印 rag.py 的切分信息，正常现象
from rag import client, chunks, retrieve, retrieve_embedding

app = FastAPI(title="制度问答 RAG 服务")


@app.post("/ask")
def ask(question: str):
    # 1. 检索：找出和问题最相关的 2 块
    relevant = retrieve_embedding(question, chunks, top_k=2)

    # 2. 拼 context：把选中的块拼成文本
    context = "\n".join([f"- {chunk}" for chunk, score in relevant])

    # 3. 拼 prompt：约束 AI 只基于 context 回答
    prompt = f"""请严格根据以下公司制度内容回答问题。如果制度里没有相关信息，就说"文档中未提及"，不要编造。

制度内容：
{context}

问题：{question}
"""

    # 4. 调 DeepSeek
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "你是一个制度问答助手，只根据提供的文档回答。"},
            {"role": "user", "content": prompt},
        ],
    )
    answer = response.choices[0].message.content

    # 5. 返回答案 + 引用来源（带相似度分数）——这就是 RAG 的"可追溯性"
    return {
        "answer": answer,
        "sources": [
            {"text": chunk, "score": round(float(score), 3)}
            for chunk, score in relevant
        ],
    }
