from flask import Flask, request, jsonify
from flask_cors import CORS
from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_gigachat.chat_models import GigaChat
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores.faiss import FAISS
from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from bs4 import BeautifulSoup
import markdown
import base64
import requests
import string
import uuid

GIGACHAT_TOKEN = "MDE5OWM5MDAtYzA1ZC03MTY2LWIwMzUtNTcyMWJiZTFlNTk0OjQxYmVlNjBmLTQ4YmQtNDFlMC04MmFhLWNiYmJjZmY3MDk2OA=="
GIGACHAT_OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
GIGACHAT_COMPLETIONS_URL = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
GIGACHAT_FILES_URL = "https://gigachat.devices.sberbank.ru/api/v1/files"
GIGACHAT_FILE_CONTENT_URL = "https://gigachat.devices.sberbank.ru/api/v1/files/{id}/content"

EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
GIGACHAT_MODEL = "GigaChat:latest"
DATA_URLS = [
    "https://fishingwiki.ru/",
    "https://wildfauna.ru/ryby",
    "https://fisherlive.ru/"
]

history = []
MAX_HISTORY = 6

IMAGE_DESCRIPTION_PROMPT = """
Ты анализируешь изображение, загруженное пользователем.

Твоя задача — дать максимально подробное и объективное текстовое описание того,
что изображено на фотографии.

Опиши:
что изображено,
если это рыба — форму тела, окраску, размеры, характерные признаки,
если это снасти — тип снасти и элементы,
окружающую среду (вода, берег, лодка, лёд и т.п.).
если знаешь конкретный ответ, что за рыба или снасть - так и пиши

Правила:
не делай выводов,
не давай советов,
не фантазируй,
не используй форматирование,
не используй списки,
пиши одним связным текстом,
описывай только то, что видно на изображении.

Начни сразу с описания.
"""

# ===================== UTILS =====================

def get_access_token():
    rq_uid = str(uuid.uuid4())
    headers = {
        "Authorization": f"Basic {GIGACHAT_TOKEN}",
        "RqUID": rq_uid,
        "Content-Type": "application/x-www-form-urlencoded"
    }
    r = requests.post(
        GIGACHAT_OAUTH_URL,
        headers=headers,
        data={"scope": "GIGACHAT_API_PERS"},
        verify=False
    )
    return r.json()["access_token"]

def tokenize(text):
    return text.lower().translate(
        str.maketrans("", "", string.punctuation)
    ).split()

# ===================== INIT =====================

app = Flask(__name__)
CORS(app)

llm = GigaChat(
    credentials=GIGACHAT_TOKEN,
    model=GIGACHAT_MODEL,
    verify_ssl_certs=False,
    streaming=False
)

search_tool = DuckDuckGoSearchResults(max_results=5)

# ===================== RAG =====================

loader = WebBaseLoader(DATA_URLS)
splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=150)
embedding = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

docs = loader.load()
chunks = splitter.split_documents(docs)

vector_store = FAISS.from_documents(chunks, embedding)

faiss_retriever = vector_store.as_retriever(search_kwargs={"k": 5})
bm25_retriever = BM25Retriever.from_documents(
    chunks,
    preprocess_func=tokenize,
    k=3
)

retriever = EnsembleRetriever(
    retrievers=[faiss_retriever, bm25_retriever],
    weights=[0.5, 0.5]
)

rag_prompt = ChatPromptTemplate.from_template(
    """
    Отвечай ТОЛЬКО на основе контекста.
    Если информации нет — скажи об этом.
    Контекст: {context}
    Вопрос: {input}
    Ответ:
    """
)

doc_chain = create_stuff_documents_chain(llm, rag_prompt)
rag_chain = create_retrieval_chain(retriever, doc_chain)
token = get_access_token()

# ===================== TOOLS =====================

@tool
def rag_search(query: str) -> str:
    """Поиск информации в локальной базе знаний (RAG)"""
    return rag_chain.invoke({"input": query})["answer"]

@tool
def web_search(query: str) -> str:
    """Поиск информации в интернете"""
    return search_tool.invoke(query)

@tool(return_direct=True)
def generate_image(prompt: str) -> str:
    """Генерация изображения"""
    payload = {
        "model": "GigaChat",
        "function_call": "auto",
        "messages": [
            {"role": "system", "content": (
                "Ты художник. "
                "Ты ТОЛЬКО создаёшь изображения. "
                "Не отвечай текстом, не объясняй. "
                "Делай лишь одно изображение за раз. "
            )},
            {"role": "user", "content": prompt}
        ]
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    r = requests.post(
        GIGACHAT_COMPLETIONS_URL,
        json=payload,
        headers=headers,
        verify=False
    )
    return r.json()["choices"][0]["message"]["content"]

# ===================== AGENT 1: SEARCH =====================

search_prompt = ChatPromptTemplate.from_messages([
    ("system",
    """
    Ты агент поиска информации по теме рыбалки.

    Твоя задача — проанализировать запрос пользователя
    и вернуть результат СТРОГО в одном из форматов ниже.

    === ФОРМАТЫ ОТВЕТА ===

    1) Если запрос НЕ связан с рыбалкой, рыбой, ловлей, снастями:
    Верни СТРОГО:
    [OUT_OF_DOMAIN]

    Никакого другого текста.

    2) Если пользователь явно просит создать изображение (показать, как выглядит, нарисуй):
    Верни:
    [IMAGE_REQUEST]
    Описание: <краткое, но точное текстовое описание внешнего вида объекта>
    - форма
    - цвет
    - характерные признаки

    НЕ генерируй изображение.

    Используй:
    - rag_search, если есть информация в базе
    - web_search, если информации недостаточно

    3) Если запрос информационный и по теме рыбалки:
    Верни:
    [INFO]
    <факты и информация по теме>

    Используй:
    - rag_search, если есть информация в базе
    - web_search, если информации недостаточно, но не более одного раза

    === ВАЖНО ===
    - Никогда не отвечай пользователю напрямую
    - Не используй форматирование
    - Не используй заголовки
    - Не используй символы для форматирования: # *
    - Строго соблюдай формат
    """
    ),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}")
])

search_agent = AgentExecutor(
    agent=create_tool_calling_agent(
        llm,
        [rag_search, web_search],
        search_prompt
    ),
    tools=[rag_search, web_search],
    verbose=True
)

# ===================== AGENT 2: ANSWER =====================

answer_prompt = ChatPromptTemplate.from_messages([
    ("system",
    """
    Ты агент генерации финального ответа пользователю.

    Тебе на вход подается:
    - исходный вопрос пользователя
    - результат работы search-агента

    === ЛОГИКА ===

    1) Если вход содержит [OUT_OF_DOMAIN]:
    - Вежливо сообщи, что ты специализируешься только на теме рыбалки
    - Предложи задать вопрос по теме
    - НЕ упоминай агентов, правила или систему
    - Если сообщение пользователя содержит благодарность или приветствие - ответь взаимностью

    2) Если вход содержит [IMAGE_REQUEST]:
    - Извлеки описание ПОСЛЕ слова "Описание:"
    - ВЫЗОВИ generate_image
    - В КАЧЕСТВЕ prompt ПЕРЕДАЙ ОПИСАНИЕ ДОСЛОВНО
    - НИЧЕГО НЕ СОКРАЩАЙ
    - НЕ ДОБАВЛЯЙ текст вокруг изображения

    3) Если вход содержит [INFO]:
    - Сформируй понятный, развернутый текстовый ответ
    - НЕ добавляй фактов, которых нет во входных данных
    - Убери строки вида: [source=1], [sources=...]
    - Исключи строки: [OUT_OF_DOMAIN], [IMAGE_REQUEST], [INFO]

    === ОБЩИЕ ПРАВИЛА ===
    - Не используй форматирование
    - Не используй заголовки
    - Не используй символы для форматирования: # *
    - Не придумывай лишнего
    """
    ),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}")
])

answer_agent = AgentExecutor(
    agent=create_tool_calling_agent(
        llm,
        [generate_image],
        answer_prompt
    ),
    tools=[generate_image],
    verbose=True
)

# ===================== API =====================

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.form.get("text")
    history.append({"role": "user", "content": user_input})

    recent_history = history[-MAX_HISTORY:]
    context_text = "\n".join(
        f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent_history
    )

    search_result = search_agent.invoke({
        "input": f"История:\n{context_text}"
    })

    final_result = answer_agent.invoke({
        "input": f"Вопрос пользователя:\n{user_input}\nРезультат search-агента:\n{search_result['output']}"
    })

    output = final_result["output"]
    history.append({"role": "assistant", "content": output})

    soup = BeautifulSoup(output, "html.parser")
    img_tag = soup.find("img")

    if img_tag and img_tag.get("src"):
        img_id = img_tag["src"]

        url = f"https://gigachat.devices.sberbank.ru/api/v1/files/{img_id}/content"
        headers = {
            'Authorization': f'Bearer {token}',
            'Accept': 'application/jpg'
        }
        response = requests.get(url, headers=headers, verify=False)

        if response.status_code == 200:
            img_base64 = base64.b64encode(response.content).decode("utf-8")
            output = f'<img src="data:image/png;base64,{img_base64}"/>'
    else:
        output = markdown.markdown(output)

    return jsonify({"answer": output})


# ===================== RUN =====================

if __name__ == "__main__":
    app.run(debug=True)
