import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)

df = X.copy()
df['target'] = y

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "XGBoost": XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss'),
    "CatBoost": CatBoostClassifier(random_state=42, verbose=0)
}

accuracies = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracies[name] = accuracy_score(y_test, y_pred)

sns.pairplot(df, hue='target', palette='husl')
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(x=list(accuracies.keys()), y=list(accuracies.values()), palette='viridis')
plt.title('Сравнение точности моделей')
plt.ylabel('Точность (Accuracy)')
plt.xticks(rotation=45)
plt.show()

best_model_name = max(accuracies, key=accuracies.get)
best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.title(f'Матрица ошибок для {best_model_name}')
plt.xlabel('Предсказанные значения')
plt.ylabel('Истинные значения')
plt.show()

plt.figure(figsize=(15, 10))
plot_tree(models["Decision Tree"], feature_names=iris.feature_names, class_names=iris.target_names, filled=True)
plt.title('Визуализация одиночного решающего дерева')
plt.show()

rf_importances = models["Random Forest"].feature_importances_
plt.figure(figsize=(10, 6))
sns.barplot(x=rf_importances, y=X.columns, palette='magma')
plt.title('Важность признаков (Random Forest)')
plt.show()

print("Оценка точности моделей на тестовой выборке:")
for name, acc in accuracies.items():
    print(f"{name}: {acc:.4f}")

match best_model_name:
    case "Decision Tree":
        conclusion = "Одиночное решающее дерево показывает хороший базовый результат, но склонно к переобучению."
    case "Random Forest":
        conclusion = "Случайный лес демонстрирует высокую стабильность и точность благодаря усреднению множества деревьев."
    case "AdaBoost":
        conclusion = "AdaBoost показывает отличные результаты, последовательно исправляя ошибки предыдущих деревьев."
    case "XGBoost":
        conclusion = "XGBoost обеспечивает высокую точность за счет градиентного бустинга и регуляризации."
    case "CatBoost":
        conclusion = "CatBoost показывает одну из лучших точностей, эффективно обрабатывая данные."
    case _:
        conclusion = "Все ансамблевые методы показали высокие результаты."

print(f"\nЛучшая модель: {best_model_name} (Точность: {accuracies[best_model_name]:.4f})")
print(f"Вывод: {conclusion} Для данного набора данных ансамблевые методы (бустинг и случайный лес) справляются с задачей классификации лучше или на уровне одиночного дерева, обеспечивая при этом большую устойчивость к переобучению. Одиночное дерево полезно для интерпретации, а случайный лес показывает важность признаков.")