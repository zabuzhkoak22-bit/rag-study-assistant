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

# Ініціалізація LLM та локальної моделі ембедінгів
Settings.llm = Groq(model="openai/gpt-oss-120b", temperature=0.1)
Settings.embed_model = HuggingFaceEmbedding(model_name="intfloat/multilingual-e5-small")

PERSIST_DIR = "./storage"

if not os.path.exists(PERSIST_DIR):
    print("Індексація PDF-документів з папки data/...")
    documents = SimpleDirectoryReader(
        "data", file_extractor={".pdf": PDFReader()}
    ).load_data()
    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    print("Індекс успішно створено та збережено в storage/!")
else:
    print("Завантаження збереженого векторного індексу зі storage/...")
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)

# Налаштування рушія запитів (повертає 3 найбільш релевантні фрагменти)
query_engine = index.as_query_engine(similarity_top_k=3)

print("\n" + "=" * 60)
print("RAG-асистент готовий до роботи!")
print("Вводьте ваші запитання за матеріалами курсу.")
print("Для виходу введіть 'exit' або 'вихід'.")
print("=" * 60)

while True:
    user_query = input("\nВаше запитання: ").strip()
    if not user_query:
        continue
    if user_query.lower() in {"exit", "quit", "вихід"}:
        print("Роботу завершено.")
        break

    response = query_engine.query(user_query)
    print("\nВідповідь системи:")
    print(response.response)

    # Вивід використаних джерел (файл, сторінка, оцінка схожості)
    print("\nВикористані джерела:")
    for i, node in enumerate(response.source_nodes, 1):
        file_name = node.metadata.get("file_name", "Невідомий файл")
        page = node.metadata.get("page_label", "?")
        score = round(node.score, 3) if node.score is not None else 0.0
        print(f"  {i}. {file_name} (стор. {page}) — релевантність: {score}")
