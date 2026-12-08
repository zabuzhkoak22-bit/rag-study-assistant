import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Завантаження реальних результатів експерименту
df = pd.read_csv("results.csv")

strategies = df["Strategy"].tolist()
metrics = ["Context_Relevancy", "Groundedness", "Answer_Relevancy"]
metric_labels = ["Context Relevancy", "Groundedness", "Answer Relevancy"]

# Налаштування стилю для академічної роботи (Times New Roman / чистий вигляд)
plt.rcParams["font.family"] = "DejaVu Sans"
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1.6, 1]}
)

# --- Лівий графік: Метрики якості RAG Triad ---
x = np.arange(len(strategies))
width = 0.25
colors = ["#2b5c8f", "#4a90e2", "#7cb5ec"]

for i, (m, label) in enumerate(zip(metrics, metric_labels)):
    vals = df[m].tolist()
    rects = ax1.bar(
        x + (i - 1) * width,
        vals,
        width,
        label=label,
        color=colors[i],
        edgecolor="black",
        linewidth=0.6,
    )
    for rect in rects:
        h = rect.get_height()
        ax1.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

ax1.set_title(
    "Оцінка якості за метриками RAG Triad", fontsize=11, fontweight="bold", pad=12
)
ax1.set_xticks(x)
ax1.set_xticklabels(strategies, fontsize=9.5)
ax1.set_ylim(0, 1.18)
ax1.set_ylabel("Значення метрики (0–1)", fontsize=9.5)
ax1.grid(axis="y", linestyle="--", alpha=0.4)
ax1.legend(frameon=True, fontsize=8.5, loc="lower right")

# --- Правий графік: Середній час відповіді ---
latencies = df["Avg_Latency_s"].tolist()
bars = ax2.bar(
    strategies,
    latencies,
    width=0.45,
    color=["#5b9bd5", "#ed7d31", "#70ad47"],
    edgecolor="black",
    linewidth=0.6,
)

for bar in bars:
    h = bar.get_height()
    ax2.annotate(
        f"{h:.2f} с",
        xy=(bar.get_x() + bar.get_width() / 2, h),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )

ax2.set_title(
    "Середній час генерації відповіді", fontsize=11, fontweight="bold", pad=12
)
ax2.set_xticks(range(len(strategies)))
ax2.set_xticklabels(strategies, fontsize=9.5, rotation=12)
ax2.set_ylim(0, max(latencies) * 1.22)
ax2.set_ylabel("Час, с", fontsize=9.5)
ax2.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("chart_rag_comparison.png", dpi=300)
print("Графік успішно збережено у файл chart_rag_comparison.png!")
