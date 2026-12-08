# Локальна RAG-система для роботи з навчально-методичними матеріалами

Курсова робота з розробки та експериментального дослідження системи генерації відповідей, доповненої пошуком (Retrieval-Augmented Generation, RAG), на базі навчальних матеріалів дисципліни «Управління програмними проєктами» (НУВГП).

## Технологічний стек
* **Фреймворк оркестрації:** LlamaIndex
* **Модель ембедінгів:** `intfloat/multilingual-e5-small` (локальний інференс на CPU)
* **Велика мовна модель (LLM):** `openai/gpt-oss-120b` (через Groq API)
* **Оцінювання якості:** RAG Triad (`ContextRelevancyEvaluator`, `FaithfulnessEvaluator`, `RelevancyEvaluator`)

## Структура проєкту
* `main.py` — базовий конвеєр RAG із локальним кешуванням векторного індексу (`storage/`).
* `experiments.py` — експериментальне порівняння трьох стратегій пошуку (`Basic RAG`, `Sentence-Window`, `Auto-Merging`) за метриками RAG Triad.
* `plot_results.py` — візуалізація результатів експерименту (`results.csv` $\rightarrow$ `chart_rag_comparison.png`).
* `data/` — корпус вхідних PDF-документів (54 сторінки).

## Запуск проєкту
1. Створити віртуальне середовище та встановити залежності:
   ```bash
   python -m venv venv
   source venv/Scripts/activate
   pip install -r requirements.txt