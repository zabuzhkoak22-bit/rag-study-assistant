import os
from dotenv import load_dotenv
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    Settings,
    StorageContext,
    load_index_from_storage,
)
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.readers.file import PDFReader

load_dotenv()

# 1. Встав сюди текстову LLM-модель зі списку Groq
Settings.llm = Groq(model="openai/gpt-oss-120b", temperature=0.1)

# 2. Локальна багатомовна модель ембедінгів
Settings.embed_model = HuggingFaceEmbedding(model_name="intfloat/multilingual-e5-small")

PERSIST_DIR = "./storage"

# 3. Якщо індекс уже є на диску — завантажуємо за 2 секунди, інакше будуємо і зберігаємо
if not os.path.exists(PERSIST_DIR):
    print(
        "Завантаження PDF-документів з папки data/ та побудова індексу (лише 1 раз)..."
    )
    file_extractor = {".pdf": PDFReader()}
    documents = SimpleDirectoryReader("data", file_extractor=file_extractor).load_data()
    print(f"Успішно завантажено сторінок: {len(documents)}")

    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    print("Індекс збережено в папку storage/!")
else:
    print("Завантаження готового індексу з диска (це займе кілька секунд)...")
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)

# 4. Запит до RAG-системи
query_engine = index.as_query_engine(similarity_top_k=3)
question = "Які основні теми розглядаються у цих документах?"
print(f"\nЗапит: {question}\n")

response = query_engine.query(question)
print("Відповідь RAG-системи:")
print(response)
