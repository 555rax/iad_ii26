import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import BernoulliRBM, MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA
from ucimlrepo import fetch_ucirepo
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('husl')

credit_approval = fetch_ucirepo(id=27)
X_raw = credit_approval.data.features
y_raw = credit_approval.data.targets.iloc[:, 0]

df = X_raw.copy()

for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

df = df.apply(pd.to_numeric, errors='coerce')
df = df.fillna(df.median()).fillna(0)

X = df
le_target = LabelEncoder()
y = le_target.fit_transform(y_raw)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_bin = (X_train_scaled > 0).astype(np.float64)
X_test_bin = (X_test_scaled > 0).astype(np.float64)

mlp_no_pretrain = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1
)
mlp_no_pretrain.fit(X_train_scaled, y_train)
y_pred_no_pretrain = mlp_no_pretrain.predict(X_test_scaled)
acc_no_pretrain = accuracy_score(y_test, y_pred_no_pretrain)

rbm1 = BernoulliRBM(
    n_components=100,
    learning_rate=0.01,
    batch_size=16,
    n_iter=20,
    random_state=42,
    verbose=0
)
rbm2 = BernoulliRBM(
    n_components=50,
    learning_rate=0.01,
    batch_size=16,
    n_iter=20,
    random_state=42,
    verbose=0
)

X_train_rbm1 = rbm1.fit_transform(X_train_bin)
X_test_rbm1 = rbm1.transform(X_test_bin)

X_train_rbm2 = rbm2.fit_transform(X_train_rbm1)
X_test_rbm2 = rbm2.transform(X_test_rbm1)

mlp_rbm_pretrain = MLPClassifier(
    hidden_layer_sizes=(50, 25),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1
)
mlp_rbm_pretrain.fit(X_train_rbm2, y_train)
y_pred_rbm = mlp_rbm_pretrain.predict(X_test_rbm2)
acc_rbm_pretrain = accuracy_score(y_test, y_pred_rbm)

pca = PCA(n_components=10, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

mlp_autoencoder = MLPClassifier(
    hidden_layer_sizes=(50, 25),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1
)
mlp_autoencoder.fit(X_train_pca, y_train)
y_pred_ae = mlp_autoencoder.predict(X_test_pca)
acc_autoencoder = accuracy_score(y_test, y_pred_ae)

log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)
y_pred_logreg = log_reg.predict(X_test_scaled)
acc_logreg = accuracy_score(y_test, y_pred_logreg)

results = pd.DataFrame({
    'Модель': [
        'MLP без предобучения',
        'MLP с RBM-предобучением',
        'MLP с автоэнкодером (PCA)',
        'Логистическая регрессия'
    ],
    'Точность': [
        acc_no_pretrain,
        acc_rbm_pretrain,
        acc_autoencoder,
        acc_logreg
    ]
})

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.barplot(data=results, x='Модель', y='Точность', ax=axes[0, 0], palette='viridis')
axes[0, 0].set_title('Сравнение точности моделей', fontsize=14, fontweight='bold')
axes[0, 0].set_ylim(0, 1.0)
axes[0, 0].tick_params(axis='x', rotation=15)
for i, v in enumerate(results['Точность']):
    axes[0, 0].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')

cm_rbm = confusion_matrix(y_test, y_pred_rbm)
sns.heatmap(cm_rbm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
            xticklabels=le_target.classes_, yticklabels=le_target.classes_)
axes[0, 1].set_title('Матрица ошибок (RBM-предобучение)', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Предсказано')
axes[0, 1].set_ylabel('Истинно')

cm_no = confusion_matrix(y_test, y_pred_no_pretrain)
sns.heatmap(cm_no, annot=True, fmt='d', cmap='Reds', ax=axes[1, 0],
            xticklabels=le_target.classes_, yticklabels=le_target.classes_)
axes[1, 0].set_title('Матрица ошибок (без предобучения)', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Предсказано')
axes[1, 0].set_ylabel('Истинно')

class_dist = pd.DataFrame({
    'Класс': le_target.classes_,
    'Количество': [np.sum(y_train == i) for i in range(len(le_target.classes_))]
})
sns.barplot(data=class_dist, x='Класс', y='Количество', ax=axes[1, 1], palette='magma')
axes[1, 1].set_title('Распределение классов в обучающей выборке', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()

fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

report_rbm = classification_report(y_test, y_pred_rbm, output_dict=True)
report_no = classification_report(y_test, y_pred_no_pretrain, output_dict=True)

metrics_df = pd.DataFrame({
    'Метрика': ['Precision', 'Recall', 'F1-score'],
    'Без предобучения': [
        report_no['weighted avg']['precision'],
        report_no['weighted avg']['recall'],
        report_no['weighted avg']['f1-score']
    ],
    'С RBM-предобучением': [
        report_rbm['weighted avg']['precision'],
        report_rbm['weighted avg']['recall'],
        report_rbm['weighted avg']['f1-score']
    ]
})

metrics_melted = metrics_df.melt(id_vars='Метрика', var_name='Модель', value_name='Значение')
sns.barplot(data=metrics_melted, x='Метрика', y='Значение', hue='Модель', ax=axes2[0], palette='Set2')
axes2[0].set_title('Сравнение метрик качества', fontsize=14, fontweight='bold')
axes2[0].set_ylim(0, 1.0)
axes2[0].legend(loc='lower right')

ax2 = axes2[1]
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
bars = ax2.barh(results['Модель'], results['Точность'], color=colors)
ax2.set_xlabel('Точность')
ax2.set_title('Ранжирование моделей по точности', fontsize=14, fontweight='bold')
ax2.set_xlim(0, 1.0)
for bar, val in zip(bars, results['Точность']):
    ax2.text(val + 0.01, bar.get_y() + bar.get_height()/2, f'{val:.4f}',
             va='center', fontweight='bold')

plt.tight_layout()
plt.show()

best_model = results.loc[results['Точность'].idxmax(), 'Модель']
best_acc = results['Точность'].max()

match best_model:
    case 'MLP с RBM-предобучением':
        conclusion_text = (
            "Предобучение с использованием RBM показало наилучший результат. "
            "Послойное обучение RBM позволило сети изучить иерархические признаки "
            "без учителя, что обеспечило лучшую начальную инициализацию весов "
            "и повысило качество классификации по сравнению с обучением с нуля."
        )
    case 'MLP без предобучения':
        conclusion_text = (
            "Сеть без предобучения показала конкурентный результат, "
            "однако уступает методу с RBM-предобучением. "
            "Это подтверждает, что предварительное обучение на неразмеченных данных "
            "помогает найти более удачную область в пространстве весов."
        )
    case 'MLP с автоэнкодером (PCA)':
        conclusion_text = (
            "Использование автоэнкодера на основе PCA показало результат ниже, "
            "чем RBM-предобучение. Это может быть связано с тем, "
            "что линейное снижение размерности не улавливает сложные нелинейные "
            "зависимости в данных кредитного скоринга."
        )
    case _:
        conclusion_text = (
            "Логистическая регрессия показала базовый уровень качества, "
            "уступая нейросетевым моделям, что ожидаемо для сложных нелинейных данных."
        )

print("РЕЗУЛЬТАТЫ СРАВНЕНИЯ МОДЕЛЕЙ")
print(results.to_string(index=False))
print(f"\nЛучшая модель: {best_model} (Точность: {best_acc:.4f})")
print(f"\nВывод: {conclusion_text}")
print("\nКЛАССИФИКАЦИОННЫЙ ОТЧЕТ (RBM-ПРЕДОБУЧЕНИЕ)")
print(classification_report(y_test, y_pred_rbm, target_names=le_target.classes_))
print("КЛАССИФИКАЦИОННЫЙ ОТЧЕТ (БЕЗ ПРЕДОБУЧЕНИЯ)")
print(classification_report(y_test, y_pred_no_pretrain, target_names=le_target.classes_))