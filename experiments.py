import os
import time
import csv
from dotenv import load_dotenv
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    Settings,
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.node_parser import (
    SentenceSplitter,
    SentenceWindowNodeParser,
    HierarchicalNodeParser,
    get_leaf_nodes,
)
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.evaluation import (
    FaithfulnessEvaluator,
    RelevancyEvaluator,
    ContextRelevancyEvaluator,
)
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.readers.file import PDFReader

load_dotenv()

Settings.llm = Groq(model="openai/gpt-oss-120b", temperature=0.1)
Settings.embed_model = HuggingFaceEmbedding(model_name="intfloat/multilingual-e5-small")

documents = SimpleDirectoryReader(
    "data", file_extractor={".pdf": PDFReader()}
).load_data()

test_questions = [
    "У чому різниця між CAPEX та OPEX при плануванні бюджету ІТ-проєкту?",
    "Як визначається критичний шлях у мережевому графіку та що таке буфери за методом критичного ланцюга?",
    "Які специфічні ІТ-ризики виділяють у програмній інженерії та як формується реєстр ризиків?",
    "Для чого використовується матриця RACI та як організовується управління комунікаціями зі стейкхолдерами?",
    "Що таке технічний борг і як його інтегрують в ітераційний план розробки?",
]

BASE_DIR = "./storage_exp"


def get_basic_engine():
    p = f"{BASE_DIR}/basic"
    if not os.path.exists(p):
        nodes = SentenceSplitter(
            chunk_size=512, chunk_overlap=50
        ).get_nodes_from_documents(documents)
        index = VectorStoreIndex(nodes)
        index.storage_context.persist(persist_dir=p)
    else:
        index = load_index_from_storage(StorageContext.from_defaults(persist_dir=p))
    return index.as_query_engine(similarity_top_k=3)


def get_sentence_window_engine():
    p = f"{BASE_DIR}/window"
    if not os.path.exists(p):
        parser = SentenceWindowNodeParser.from_defaults(
            window_size=3,
            window_metadata_key="window",
            original_text_metadata_key="original_text",
        )
        nodes = parser.get_nodes_from_documents(documents)
        index = VectorStoreIndex(nodes)
        index.storage_context.persist(persist_dir=p)
    else:
        index = load_index_from_storage(StorageContext.from_defaults(persist_dir=p))
    return index.as_query_engine(
        similarity_top_k=3,
        node_postprocessors=[
            MetadataReplacementPostProcessor(target_metadata_key="window")
        ],
    )


def get_auto_merging_engine():
    p = f"{BASE_DIR}/merging"
    if not os.path.exists(p):
        parser = HierarchicalNodeParser.from_defaults(chunk_sizes=[1024, 512, 128])
        nodes = parser.get_nodes_from_documents(documents)
        leaf_nodes = get_leaf_nodes(nodes)
        sc = StorageContext.from_defaults()
        sc.docstore.add_documents(nodes)
        index = VectorStoreIndex(leaf_nodes, storage_context=sc)
        index.storage_context.persist(persist_dir=p)
    else:
        sc = StorageContext.from_defaults(persist_dir=p)
        index = load_index_from_storage(sc)
    base_retriever = index.as_retriever(similarity_top_k=6)
    retriever = AutoMergingRetriever(base_retriever, sc, verbose=False)
    return RetrieverQueryEngine.from_args(retriever)


print("Підготовка індексів (збережуться у storage_exp/)...")
engines = {
    "Basic RAG": get_basic_engine(),
    "Sentence-Window": get_sentence_window_engine(),
    "Auto-Merging": get_auto_merging_engine(),
}

# Ініціалізація оцінювачів RAG Triad (LLM-as-a-Judge)
context_eval = ContextRelevancyEvaluator(llm=Settings.llm)
faithful_eval = FaithfulnessEvaluator(llm=Settings.llm)
relevancy_eval = RelevancyEvaluator(llm=Settings.llm)

summary_rows = []

print("\nЗапуск експерименту на 5 контрольних запитаннях (оцінка RAG Triad)...")
for name, engine in engines.items():
    times, ctx_scores, faith_scores, rel_scores = [], [], [], []
    print(f"\n--- Тестування стратегії: {name} ---")

    for idx, q in enumerate(test_questions, 1):
        t0 = time.time()
        response = engine.query(q)
        dt = time.time() - t0
        times.append(dt)

        c_res = context_eval.evaluate_response(query=q, response=response)
        f_res = faithful_eval.evaluate_response(query=q, response=response)
        r_res = relevancy_eval.evaluate_response(query=q, response=response)

        ctx_scores.append(c_res.score if c_res.score is not None else 0.0)
        faith_scores.append(1.0 if f_res.passing else 0.0)
        rel_scores.append(1.0 if r_res.passing else 0.0)

        print(
            f"  [{idx}/5] Час: {dt:.2f}с | Context: {ctx_scores[-1]:.2f} | Groundedness: {faith_scores[-1]:.2f} | Relevance: {rel_scores[-1]:.2f}"
        )
        time.sleep(
            2
        )  # Невелика пауза, щоб не перевищити безкоштовний ліміт запитів/хв у Groq

    avg_time = round(sum(times) / len(times), 2)
    avg_ctx = round(sum(ctx_scores) / len(ctx_scores), 3)
    avg_faith = round(sum(faith_scores) / len(faith_scores), 3)
    avg_rel = round(sum(rel_scores) / len(rel_scores), 3)

    summary_rows.append([name, avg_time, avg_ctx, avg_faith, avg_rel])

# Зберігаємо підсумкову таблицю у CSV
with open("results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "Strategy",
            "Avg_Latency_s",
            "Context_Relevancy",
            "Groundedness",
            "Answer_Relevancy",
        ]
    )
    writer.writerows(summary_rows)

print("\n=== ПІДСУМКОВА ТАБЛИЦЯ ДЛЯ КУРСОВОЇ (збережено в results.csv) ===")
for row in summary_rows:
    print(
        f"{row[0]:<18} | Час: {row[1]} с | Context: {row[2]} | Groundedness: {row[3]} | Relevance: {row[4]}"
    )
