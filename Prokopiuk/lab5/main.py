"""Лабораторная работа №5 (ИАД), вариант 12.

KDD Cup 1999: бинарная классификация сетевых подключений
"normal" (0) vs "attack" (1). Сравниваются одиночное дерево решений,
случайный лес и бустинг (AdaBoost, CatBoost, XGBoost) по recall класса
"атака" и времени обучения.
"""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

DATA_PATH = HERE / "kddcup.data_10_percent_corrected"

# Стандартные имена 41 признака KDD Cup 1999 + метка класса.
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label",
]
CATEGORICAL = ["protocol_type", "service", "flag"]


def timestamp() -> str:
    return f"{datetime.now():%Y%m%d_%H%M%S}"


class Logger:
    """Пишет сообщения одновременно в консоль и в текстовый файл."""

    def __init__(self, path: Path):
        self.path = path
        self._f = open(path, "w", encoding="utf-8")

    def __call__(self, msg: str = "") -> None:
        print(msg)
        self._f.write(str(msg) + "\n")
        self._f.flush()

    def section(self, title: str) -> None:
        self("\n" + "=" * 68)
        self(f"=== {title} ===")
        self("=" * 68)

    def close(self) -> None:
        self._f.close()


def build_models(log: Logger) -> list[tuple[str, object]]:
    """Создаёт модели; отсутствующие пакеты бустинга пропускаются."""
    models: list[tuple[str, object]] = [
        ("DecisionTree", DecisionTreeClassifier(random_state=42)),
        ("RandomForest", RandomForestClassifier(
            n_estimators=100, max_depth=20, n_jobs=-1, random_state=42
        )),
        # По умолчанию базовый оценщик AdaBoost — пень (DecisionTree, depth=1).
        ("AdaBoost", AdaBoostClassifier(n_estimators=200, random_state=42)),
    ]

    try:
        from catboost import CatBoostClassifier
        models.append(("CatBoost", CatBoostClassifier(
            iterations=300, depth=6, verbose=False,
            random_seed=42, thread_count=-1
        )))
    except ImportError:
        log("ПРЕДУПРЕЖДЕНИЕ: пакет catboost не установлен — модель пропущена.")

    try:
        from xgboost import XGBClassifier
        models.append(("XGBoost", XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            tree_method="hist", n_jobs=-1, random_state=42,
            eval_metric="logloss"
        )))
    except ImportError:
        log("ПРЕДУПРЕЖДЕНИЕ: пакет xgboost не установлен — модель пропущена.")

    return models


def write_metrics(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_bars(names: list[str], values: list[float], ylabel: str,
              title: str, path: Path, color: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(names, values, color=color)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{value:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(names: list[str], matrices: list[np.ndarray],
                            path: Path) -> None:
    n = len(names)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.3 * nrows),
                             squeeze=False)
    class_names = ["normal", "attack"]
    for ax, name, cm in zip(axes.ravel(), names, matrices):
        ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        ax.set_title(name)
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("KDD Cup 1999: матрицы ошибок на тестовой выборке")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    log = Logger(RESULTS / f"log_kdd_{timestamp()}.txt")
    log.section("ЛАБОРАТОРНАЯ РАБОТА №5 — KDD CUP 1999 (БИНАРНАЯ КЛАССИФИКАЦИЯ)")
    log("Вариант 12: normal vs attack")

    # ---------- Данные ----------
    log.section("ДАННЫЕ")
    df = pd.read_csv(DATA_PATH, header=None, names=COLUMNS)
    log(f"Загружено строк: {len(df)}, колонок: {df.shape[1]}")
    log(f"Файл: {DATA_PATH.name}")

    df["label"] = df["label"].astype(str).str.rstrip(".")
    df["attack"] = (df["label"] != "normal").astype(np.int8)

    counts = df["attack"].value_counts().sort_index()
    shares = df["attack"].value_counts(normalize=True).sort_index()
    log("Распределение классов:")
    log(f"  normal (0): {counts[0]:7d}  ({shares[0] * 100:5.2f}%)")
    log(f"  attack (1): {counts[1]:7d}  ({shares[1] * 100:5.2f}%)")
    log(f"  уникальных меток: {df['label'].nunique()}")

    # ---------- Кодирование и разбиение ----------
    log.section("ПРИЗНАКИ И РАЗБИЕНИЕ")
    X = df.drop(columns=["label", "attack"])
    y = df["attack"].to_numpy()
    log(f"Размер X до One-Hot Encoding: {X.shape}")
    X = pd.get_dummies(X, columns=CATEGORICAL, dtype=np.int8)
    log(f"Размер X после One-Hot Encoding: {X.shape}")
    log(f"Категориальные признаки: {CATEGORICAL}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    log(f"train={len(X_train)}, test={len(X_test)}")
    log(f"attack в train: {y_train.mean() * 100:.2f}%, "
        f"в test: {y_test.mean() * 100:.2f}%")

    # ---------- Обучение и оценка ----------
    models = build_models(log)
    log(f"Моделей к обучению: {len(models)}")

    rows: list[dict] = []
    matrices: list[np.ndarray] = []
    names: list[str] = []
    metrics_path = RESULTS / "metrics.csv"

    for name, model in models:
        log.section(f"МОДЕЛЬ: {name}")
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - start

        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        log(f"Время обучения: {train_time:.2f} с")
        log(f"accuracy={accuracy:.4f}, precision(attack)={precision:.4f}, "
            f"recall(attack)={recall:.4f}, f1(attack)={f1:.4f}")
        log("Матрица ошибок [[TN FP], [FN TP]]:")
        log(f"  {cm.tolist()}")
        log("classification_report:")
        log(classification_report(y_test, y_pred,
                                  target_names=["normal", "attack"],
                                  digits=4, zero_division=0))

        rows.append({
            "model": name,
            "accuracy": round(accuracy, 6),
            "precision_attack": round(precision, 6),
            "recall_attack": round(recall, 6),
            "f1_attack": round(f1, 6),
            "train_time_sec": round(train_time, 4),
        })
        names.append(name)
        matrices.append(cm)
        write_metrics(metrics_path, rows)

    # ---------- Сводка ----------
    log.section("СВОДНАЯ ТАБЛИЦА")
    header = (f"{'model':<14}{'accuracy':>10}{'precision':>11}"
              f"{'recall':>9}{'f1':>9}{'time, s':>10}")
    log(header)
    log("-" * len(header))
    for r in rows:
        log(f"{r['model']:<14}{r['accuracy']:>10.4f}"
            f"{r['precision_attack']:>11.4f}{r['recall_attack']:>9.4f}"
            f"{r['f1_attack']:>9.4f}{r['train_time_sec']:>10.2f}")

    best_recall = max(rows, key=lambda r: r["recall_attack"])
    fastest = min(rows, key=lambda r: r["train_time_sec"])
    log("")
    log(f"Лучший recall класса 'атака': {best_recall['model']} "
        f"({best_recall['recall_attack']:.4f}).")
    log(f"Самое быстрое обучение: {fastest['model']} "
        f"({fastest['train_time_sec']:.2f} с).")
    log("Вывод: для обнаружения вторжений важнее не пропускать атаки, "
        "поэтому приоритет — recall класса 'атака' при приемлемом времени "
        "обучения.")

    # ---------- Графики ----------
    plot_bars(names, [r["recall_attack"] for r in rows],
              "Recall (класс «атака»)",
              "KDD Cup 1999: recall по моделям",
              RESULTS / "recall_comparison.png", "#4c72b0")
    plot_bars(names, [r["train_time_sec"] for r in rows],
              "Время обучения, с",
              "KDD Cup 1999: время обучения моделей",
              RESULTS / "time_comparison.png", "#55a868")
    plot_confusion_matrices(names, matrices, RESULTS / "confusion_matrices.png")

    log("")
    log(f"Метрики: {metrics_path}")
    log(f"Графики: {RESULTS}")
    log(f"Лог:     {log.path}")
    log.close()


if __name__ == "__main__":
    main()
