"""
最小 RAG 闭环：让 AI 基于"你的文档"回答问题，而不是瞎编。

三步：
1. 切分：把文档切成小块
2. 检索：用户提问时，找出和问题最相关的块（用 TfidfVectorizer 算相似度）
3. 拼 prompt：把选中的块 + 问题一起发给 DeepSeek，让它基于文档回答

运行：python rag.py
"""

import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

# ---------- 1. 你的文档（换成任何你想让 AI 记住的内容）----------
DOCUMENT = """
公司请假制度：员工请假需提前3天在OA系统提交申请，事假每月不超过3天，病假需提供医院证明。
年假规定：入职满一年享有5天年假，满三年10天，年假需提前5天申请，未休年假年底清零。
报销流程：差旅费报销需在出差结束后7天内提交发票，住宿费上限每晚500元，交通费实报实销。
考勤规则：上班时间为9:00-18:00，迟到超过30分钟扣半天工资，每月迟到三次以上扣全勤奖。
加班政策：加班需主管审批，加班费按1.5倍工资计算，法定节假日加班按3倍计算。
"""

# ---------- 2. 切分：按句子切成块 ----------
def split_document(text, chunk_size=60):
    # 按句号/换行切成句子，再把短句合并成块
    sentences = [s.strip() for s in text.replace("。", "。\n").split("\n") if s.strip()]
    chunks = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) > chunk_size and current:
            chunks.append(current)
            current = sentence
        else:
            current += sentence
    if current:
        chunks.append(current)
    return chunks

chunks = split_document(DOCUMENT)
print(f"[切分] 文档切成 {len(chunks)} 块：")
for i, c in enumerate(chunks):
    print(f"  {i}: {c}")

# ---------- 3. 检索：用 TF-IDF 算相似度，取最相关的 2 块 ----------
def retrieve(question, chunks, top_k=2):
    vectorizer = TfidfVectorizer(analyzer="char")  # 中文按字切分，简单有效
    corpus = [question] + chunks
    tfidf = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(tfidf[0:1], tfidf[1:])[0]
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    return [(chunks[i], similarities[i]) for i in top_indices]

def retrieve_embedding(question, chunks, top_k=2):
    corpus = [question] + chunks
    vectors = embed_model.encode(corpus)       # 填：用 embed_model 把 corpus 变成向量
    similarities = cosine_similarity(vectors[0:1], vectors[1:])[0]
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    return [(chunks[i], similarities[i]) for i in top_indices]
# ---------- 4. 拼 prompt：把检索到的内容 + 问题发给 AI ----------
def ask_with_context(question):
    relevant = retrieve_embedding(question, chunks)
    context = "\n".join([f"- {chunk}" for chunk, score in relevant])
    print(f"\n[检索] 相关度最高的 {len(relevant)} 块：")
    for chunk, score in relevant:
        print(f"  相似度 {score:.2f}: {chunk}")

    prompt = f"""请严格根据以下公司制度内容回答问题。如果制度里没有相关信息，就说"文档中未提及"，不要编造。

制度内容：
{context}

问题：{question}
"""

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "你是一个制度问答助手，只根据提供的文档回答。"},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content

# ---------- 5. 命令行交互 ----------
if __name__ == "__main__":

    print("\nRAG 问答已启动，输入 exit 退出。可以问：年假有几天？迟到怎么扣？加班费多少？")
    while True:
        q = input("\n你: ").strip()
        print("TF-IDF:", retrieve(q, chunks))
        print("Embedding:", retrieve_embedding(q, chunks))
        if q.lower() == "exit":
            break
        if not q:
            continue
        print(f"\nAI: {ask_with_context(q)}")
