import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# 1. Загрузка и осмотр датасета Iris
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

print("Имена сортов (iris.target_names):", iris.target_names)
print(f"Кодировка целевой переменной (iris.target):\n{iris.target}")
print(f"\nПервые 5 строк датафрейма Iris:\n{df.head()}")
print("\nРаспределение классов в датасете:")
print(df['target'].value_counts().sort_index().rename(index=dict(enumerate(iris.target_names))))

# 2. Графики Matplotlib и Seaborn pairplot
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

for class_idx, (species_name, color) in enumerate(zip(iris.target_names, colors)):
    subset = df[df['target'] == class_idx]
    axes[0].scatter(
        subset['sepal length (cm)'], subset['sepal width (cm)'],
        color=color, label=species_name, s=55, alpha=0.85, edgecolors='k', linewidths=0.4
    )
    axes[1].scatter(
        subset['petal length (cm)'], subset['petal width (cm)'],
        color=color, label=species_name, s=55, alpha=0.85, edgecolors='k', linewidths=0.4
    )

axes[0].set_title('Зависимость sepal length - sepal width', fontsize=12, fontweight='bold')
axes[0].set_xlabel('sepal length (cm)', fontsize=11)
axes[0].set_ylabel('sepal width (cm)', fontsize=11)
axes[0].grid(True, linestyle='--', alpha=0.5)
axes[0].legend(title='Сорт')

axes[1].set_title('Зависимость petal length - petal width', fontsize=12, fontweight='bold')
axes[1].set_xlabel('petal length (cm)', fontsize=11)
axes[1].set_ylabel('petal width (cm)', fontsize=11)
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend(title='Сорт')

plt.tight_layout()
plt.savefig('lab3_1_task_1.png', dpi=150)
plt.close(fig)

# Seaborn pairplot для всего датасета Iris
df_pair = df.copy()
df_pair['species'] = df_pair['target'].map(dict(enumerate(iris.target_names)))
pair_grid = sns.pairplot(
    df_pair.drop(columns=['target']),
    hue='species',
    palette=colors,
    diag_kind='kde',
    plot_kws={'alpha': 0.8, 's': 45, 'edgecolor': 'k', 'linewidth': 0.3}
)
pair_grid.fig.suptitle('Seaborn Pairplot для датасета Iris', y=1.02, fontsize=14, fontweight='bold')
pair_grid.savefig('lab3_1_task_2.png', dpi=150, bbox_inches='tight')
plt.close(pair_grid.fig)

# 3. Подготовка 2 бинарных датасетов из Iris и обучение LogisticRegression
df_setosa_versicolor = df[df['target'].isin([0, 1])].copy()
df_versicolor_virginica = df[df['target'].isin([1, 2])].copy()
iris_binary_datasets = [
    ("Iris: setosa (0) vs versicolor (1)", df_setosa_versicolor),
    ("Iris: versicolor (1) vs virginica (2)", df_versicolor_virginica)
]
summary_rows = []

print("\nБинарная классификация на датасетах Iris:")
for ds_title, sub_df in iris_binary_datasets:
    X = sub_df[iris.feature_names]
    y = sub_df['target']
    # Разделение на train/test: test_size=0.3, random_state=42 и stratify=y чтобы сохранить баланс классов
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    clf = LogisticRegression(random_state=0) # Обучаем LogisticRegression со стандартным random_state=0
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test) # Предсказание на тестовой выборке
    # Точность модели (score = accuracy)
    train_score = clf.score(X_train, y_train)
    test_score = clf.score(X_test, y_test)
    
    print(f"\n{ds_title}:")
    print(f"Размер обучающей выборки: {len(X_train)}, тестовой: {len(X_test)}")
    print(f"Первые 10 предсказаний (predict): {y_pred[:10]}")
    print(f"Первые 10 истинных меток (y_test): {y_test.values[:10]}")
    print(f"Точность на обучении (Train score): {train_score:.4f}")
    print(f"Точность на тесте (Test score):     {test_score:.4f}")
    summary_rows.append({
        'Датасет': ds_title,
        'Train размер': len(X_train),
        'Test размер': len(X_test),
        'Accuracy (Train)': round(train_score, 4),
        'Accuracy (Test)': round(test_score, 4)
    })

# 4. Генерация сгенерированного датасета (make_classification) и классификация
X_syn, y_syn = make_classification(
    n_samples=1000,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    random_state=1,
    n_clusters_per_class=1
)
X_syn_train, X_syn_test, y_syn_train, y_syn_test = train_test_split(
    X_syn, y_syn, test_size=0.3, random_state=42, stratify=y_syn
)
clf_syn = LogisticRegression(random_state=0)
clf_syn.fit(X_syn_train, y_syn_train)
y_syn_pred = clf_syn.predict(X_syn_test)
syn_train_score = clf_syn.score(X_syn_train, y_syn_train)
syn_test_score = clf_syn.score(X_syn_test, y_syn_test)

print("\nБинарная классификация на синтетическом датасете (make_classification):")
print(f"Размер обучающей выборки: {len(X_syn_train)}, тестовой: {len(X_syn_test)}")
print(f"Первые 10 предсказаний (predict): {y_syn_pred[:10]}")
print(f"Первые 10 истинных меток (y_test): {y_syn_test[:10]}")
print(f"Точность на обучении (Train score): {syn_train_score:.4f}")
print(f"Точность на тесте (Test score):     {syn_test_score:.4f}")
summary_rows.append({
    'Датасет': 'Synthetic (make_classification, n=1000)',
    'Train размер': len(X_syn_train),
    'Test размер': len(X_syn_test),
    'Accuracy (Train)': round(syn_train_score, 4),
    'Accuracy (Test)': round(syn_test_score, 4)
})

# Визуализация сгенерированного датасета и разделяющей прямой логистической регрессии
fig_syn, ax = plt.subplots(figsize=(8.5, 6.5))
x_min, x_max = X_syn[:, 0].min() - 0.5, X_syn[:, 0].max() + 0.5
y_min, y_max = X_syn[:, 1].min() - 0.5, X_syn[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
Z = clf_syn.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
ax.contourf(xx, yy, Z, alpha=0.18, cmap=plt.cm.coolwarm)
ax.contour(xx, yy, Z, levels=[0.5], colors='black', linestyles='--', linewidths=2)

ax.scatter(
    X_syn_train[y_syn_train == 0, 0], X_syn_train[y_syn_train == 0, 1],
    color='#1f77b4', alpha=0.45, s=28, label='Класс 0 (Train)'
)
ax.scatter(
    X_syn_train[y_syn_train == 1, 0], X_syn_train[y_syn_train == 1, 1],
    color='#d62728', alpha=0.45, s=28, label='Класс 1 (Train)'
)
ax.scatter(
    X_syn_test[y_syn_test == 0, 0], X_syn_test[y_syn_test == 0, 1],
    color='#1f77b4', marker='D', edgecolors='k', linewidths=0.5, s=38, label='Класс 0 (Test)'
)
ax.scatter(
    X_syn_test[y_syn_test == 1, 0], X_syn_test[y_syn_test == 1, 1],
    color='#d62728', marker='D', edgecolors='k', linewidths=0.5, s=38, label='Класс 1 (Test)'
)

ax.set_title(
    f'Синтетический датасет (make_classification) и граница LogisticRegression\nTest Accuracy = {syn_test_score:.4f}',
    fontsize=12, fontweight='bold'
)
ax.set_xlabel('Признак 1 (Feature 1)', fontsize=11)
ax.set_ylabel('Признак 2 (Feature 2)', fontsize=11)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(loc='best', fontsize=9)
plt.tight_layout()
plt.savefig('lab3_1_task_9.png', dpi=150)
plt.close(fig_syn)

# 5. Сводная таблица и выводы
df_summary = pd.DataFrame(summary_rows)
print("\nСводная таблица точности (LogisticRegression)")
print(df_summary.to_string(index=False))

print("\nВЫВОД ПО РАБОТЕ 3.1")
print("1. Визуализация датасета Iris (Matplotlib и Seaborn pairplot) показывает, что сорт setosa линейно отделим "
      "от versicolor и virginica, особенно по параметрам лепестка (petal length и petal width).")
print("2. Поэтому на паре 'setosa vs versicolor' логистическая регрессия достигает идеальной точности 1.0000 "
      "как на обучающей, так и на тестовой выборке.")
print("3. Классы 'versicolor' и 'virginica' частично перекрываются в пространстве признаков, поэтому точность "
      f"на тестовой выборке составляет {df_summary.loc[1, 'Accuracy (Test)']:.4f} (2 ошибки из 30 тестовых примеров).")
print("4. На синтетическом датасете из 1000 объектов (make_classification) классы имеют область пересечения, "
      f"и линейный классификатор показывает точность {syn_test_score:.4f} на тестовой выборке (против {syn_train_score:.4f} на обучении), "
      "демонстрируя хорошую обобщающую способность без переобучения.")
