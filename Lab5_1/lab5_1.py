import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_graphviz
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix
)

# Загрузка и краткий анализ датасета diabetes.csv
df = pd.read_csv('diabetes.csv')
X = df.drop(columns=['Outcome'])
y = df['Outcome']

print("Датасет diabetes.csv:")
print(f"Размер: {df.shape[0]} строк, {df.shape[1]} столбцов")
print(f"значений NaN: {df.isna().sum().sum()}")
print("Распределение целевого класса Outcome:")
counts = y.value_counts().sort_index()
props = y.value_counts(normalize=True).sort_index() * 100
for cls_id in counts.index:
    label = 'Здоров (0)' if cls_id == 0 else 'Диабет (1)'
    print(f"  {label}: {counts[cls_id]} ({props[cls_id]:.2f}%)")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y) # 70% train / 30% test, стратификация
print(f"\nОбучающая выборка: {len(X_train)} объектов, тестовая выборка: {len(X_test)} объектов")

# 1. Классификация: LogisticRegression vs DecisionTreeClassifier (стандартные настройки)
baseline_models = {
    'LogisticRegression (default)': LogisticRegression(max_iter=1000, random_state=42),
    'DecisionTreeClassifier (default)': DecisionTreeClassifier(random_state=42)
}
baseline_results = []
fitted_baselines = {}

print("\nЗадание 1: Сравнение моделей со стандартными настройками: ")
for name, model in baseline_models.items():
    model.fit(X_train, y_train)
    fitted_baselines[name] = model
    y_pred_tr = model.predict(X_train)
    y_pred_te = model.predict(X_test)
    y_proba_tr = model.predict_proba(X_train)[:, 1]
    y_proba_te = model.predict_proba(X_test)[:, 1]
    row = {
        'Модель': name,
        'Train Acc': round(accuracy_score(y_train, y_pred_tr), 4),
        'Train ROC-AUC': round(roc_auc_score(y_train, y_proba_tr), 4),
        'Test Acc': round(accuracy_score(y_test, y_pred_te), 4),
        'Precision': round(precision_score(y_test, y_pred_te), 4),
        'Recall': round(recall_score(y_test, y_pred_te), 4),
        'F1-score': round(f1_score(y_test, y_pred_te), 4),
        'ROC-AUC': round(roc_auc_score(y_test, y_proba_te), 4),
        'PR-AUC (AP)': round(average_precision_score(y_test, y_proba_te), 4)
    }
    baseline_results.append(row)
    print(f"\n{name}:")
    print("Матрица ошибок (Test):", confusion_matrix(y_test, y_pred_te).tolist())
    if hasattr(model, 'get_depth'):
        print(f"Глубина дерева по умолчанию: {model.get_depth()}, число листьев: {model.get_n_leaves()}")

df_baseline = pd.DataFrame(baseline_results)
print("\nСводная таблица метрик по заданию 1:")
print(df_baseline.to_string(index=False))

# 2. Исследование метрики ROC-AUC в зависимости от глубины дерева
'''
Обоснование метрики ROC-AUC:
1) Выборка не сбалансирована (65.1% против 34.9%), поэтому accuracy искажает оценку.
2) В мед диагностике важно уметь гибко двигать порог вероятности ради
повышения полноты (Recall), а ROC-AUC оценивает качество ранжирования по всем порогам.
3) Подбор max_depth ведется через 10-кратную стратифицированную кросс-валидацию
строго на X_train без подглядывания к тестовой выборке.
'''
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
depths = list(range(1, 16))
depth_rows = []
for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    cv_scores = cross_val_score(dt, X_train, y_train, cv=cv, scoring='roc_auc')
    dt.fit(X_train, y_train)
    tr_auc = roc_auc_score(y_train, dt.predict_proba(X_train)[:, 1])
    te_auc = roc_auc_score(y_test, dt.predict_proba(X_test)[:, 1])
    te_f1 = f1_score(y_test, dt.predict(X_test))
    depth_rows.append({
        'max_depth': d,
        'Train ROC-AUC': round(tr_auc, 4),
        'CV ROC-AUC (mean)': round(cv_scores.mean(), 4),
        'CV ROC-AUC (std)': round(cv_scores.std(), 4),
        'Test ROC-AUC': round(te_auc, 4),
        'Test F1': round(te_f1, 4),
        'Листьев': dt.get_n_leaves()
    })

df_depth = pd.DataFrame(depth_rows)
best_idx = df_depth['CV ROC-AUC (mean)'].idxmax()
best_depth = int(df_depth.loc[best_idx, 'max_depth'])
best_cv_auc = df_depth.loc[best_idx, 'CV ROC-AUC (mean)']

print("\nЗадание 2: Зависимость ROC-AUC от глубины дерева max_depth:")
print(df_depth.to_string(index=False))
print(f"\nОптимальная глубина по 10-fold CV (ROC-AUC): max_depth = {best_depth} "
      f"(CV ROC-AUC = {best_cv_auc:.4f}, Test ROC-AUC = {df_depth.loc[best_idx, 'Test ROC-AUC']:.4f})")

# График зависимости ROC-AUC от глубины дерева
fig_d, ax_d = plt.subplots(figsize=(10, 5.8))
ax_d.plot(
    df_depth['max_depth'], df_depth['Train ROC-AUC'],
    'o-', color='#1f77b4', linewidth=2.2, label='Обучающая выборка (Train ROC-AUC)'
)
ax_d.plot(
    df_depth['max_depth'], df_depth['CV ROC-AUC (mean)'],
    's-', color='#2ca02c', linewidth=2.4, label='Кросс-валидация 10-fold на Train (CV ROC-AUC)'
)
ax_d.fill_between(
    df_depth['max_depth'],
    df_depth['CV ROC-AUC (mean)'] - df_depth['CV ROC-AUC (std)'],
    df_depth['CV ROC-AUC (mean)'] + df_depth['CV ROC-AUC (std)'],
    color='#2ca02c', alpha=0.14
)
ax_d.plot(
    df_depth['max_depth'], df_depth['Test ROC-AUC'],
    '^--', color='#ff7f0e', linewidth=2.0, label='Тестовая выборка (Test ROC-AUC, для контроля)'
)
ax_d.axvline(
    best_depth, color='#d62728', linestyle=':', linewidth=2.2,
    label=f'Оптимальная глубина: max_depth = {best_depth}'
)
ax_d.set_title('Зависимость метрики ROC-AUC от глубины решающего дерева max_depth', fontsize=13, fontweight='bold')
ax_d.set_xlabel('Максимальная глубина дерева max_depth', fontsize=11)
ax_d.set_ylabel('ROC-AUC', fontsize=11)
ax_d.set_xticks(depths)
ax_d.set_ylim(0.55, 1.05)
ax_d.grid(True, linestyle='--', alpha=0.5)
ax_d.legend(loc='lower left', fontsize=9.5)
plt.tight_layout()
plt.savefig('lab5_1_depth_curve.png', dpi=150, bbox_inches='tight')
plt.close(fig_d)


# 3. Оптимальная модель где max_depth = best_depth, визуализация дерева, важность признаков (bar chart), PR и ROC кривые:
best_tree = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
best_tree.fit(X_train, y_train)
y_pred_best = best_tree.predict(X_test)
y_proba_best = best_tree.predict_proba(X_test)[:, 1]

print(f"\nЗадание 3: Метрики оптимального дерева (max_depth={best_depth}) на Test")
print(f"  Accuracy : {accuracy_score(y_test, y_pred_best):.4f}")
print(f"  Precision: {precision_score(y_test, y_pred_best):.4f}")
print(f"  Recall   : {recall_score(y_test, y_pred_best):.4f}")
print(f"  F1-score : {f1_score(y_test, y_pred_best):.4f}")
print(f"  ROC-AUC  : {roc_auc_score(y_test, y_proba_best):.4f}")
print(f"  PR-AUC   : {average_precision_score(y_test, y_proba_best):.4f}")
print("  Матрица ошибок:", confusion_matrix(y_test, y_pred_best).tolist())

# Отрисовка дерева решений
fig_tree, ax_tree = plt.subplots(figsize=(18, 9))
plot_tree(
    best_tree,
    feature_names=X.columns.tolist(),
    class_names=['Healthy (0)', 'Diabetes (1)'],
    filled=True,
    rounded=True,
    proportion=False,
    precision=3,
    fontsize=10,
    ax=ax_tree
)
ax_tree.set_title(
    f'Решающее дерево для датасета Diabetes (оптимальная глубина max_depth = {best_depth})',
    fontsize=14, fontweight='bold', pad=12
)
plt.tight_layout()
plt.savefig('lab5_1_optimal_tree.png', dpi=150, bbox_inches='tight')
plt.close(fig_tree)

# Graphviz (делаем .dot файл)
dot_data = export_graphviz(
    best_tree,
    out_file=None,
    feature_names=X.columns.tolist(),
    class_names=['Healthy', 'Diabetes'],
    filled=True,
    rounded=True,
    special_characters=True
)
with open('lab5_1_optimal_tree.dot', 'w', encoding='utf-8') as f_dot:
    f_dot.write(dot_data)
try:
    import graphviz
    graph = graphviz.Source(dot_data)
    graph.render('lab5_1_optimal_tree_graphviz', format='png', cleanup=True)
    print("Graphviz визуализация: lab5_1_optimal_tree_graphviz.png")
except Exception:
    print("Дерево отрисовано через plot_tree (lab5_1_optimal_tree.png) "
          "и экспортировано в Graphviz dot (lab5_1_optimal_tree.dot).")

# 3.2. Важность признаков в виде столбчатой диаграммы
importances = pd.Series(best_tree.feature_importances_, index=X.columns).sort_values(ascending=True)
print("\nВажность признаков для оптимального дерева:")
print(importances.sort_values(ascending=False).round(4).to_string())
fig_imp, ax_imp = plt.subplots(figsize=(9.5, 5.2))
bar_colors = ['#1f77b4' if v > 0 else '#cccccc' for v in importances.values]
bars = ax_imp.barh(importances.index, importances.values, color=bar_colors, edgecolor='black', linewidth=0.6)
for bar, val in zip(bars, importances.values):
    ax_imp.text(val + 0.012, bar.get_y() + bar.get_height() / 2, f'{val:.4f}', va='center', fontsize=10)
ax_imp.set_title(f'Важность признаков — DecisionTree, max_depth={best_depth}', fontsize=12.5, fontweight='bold')
ax_imp.set_xlabel('Важность признака (доля снижения критерия Джини)', fontsize=11)
ax_imp.set_ylabel('Признак', fontsize=11)
ax_imp.set_xlim(0, max(importances.values) + 0.12)
ax_imp.grid(True, axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('lab5_1_feature_importances.png', dpi=150, bbox_inches='tight')
plt.close(fig_imp)

# 3.3. PR и ROC кривые для оптимального дерева (в сравнении с базовым деревом и LogReg)
fig_pr_roc, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(14, 5.8))
compare_curves = [
    (f'Optimal DecisionTree (max_depth={best_depth})', best_tree, '#1f77b4', '-', 2.6),
    ('Default DecisionTree (max_depth=None)', fitted_baselines['DecisionTreeClassifier (default)'], '#ff7f0e', '--', 1.9),
    ('LogisticRegression (default)', fitted_baselines['LogisticRegression (default)'], '#2ca02c', '-.', 1.9)
]
for label, model, color, ls, lw in compare_curves:
    probs = model.predict_proba(X_test)[:, 1]
    pr_p, pr_r, _ = precision_recall_curve(y_test, probs)
    ap = average_precision_score(y_test, probs)
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc_val = roc_auc_score(y_test, probs)
    ax_pr.plot(pr_r, pr_p, color=color, linestyle=ls, linewidth=lw, label=f'{label} (AP={ap:.4f})')
    ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f'{label} (AUC={auc_val:.4f})')

# Базовая линия для PR (доля положительного класса) и ROC (случайный классификатор)
pos_rate = y_test.mean()
ax_pr.axhline(pos_rate, color='gray', linestyle=':', linewidth=1.4, label=f'Случайный классификатор ({pos_rate:.2f})')
ax_pr.set_title('Кривая Precision-Recall (PR)', fontsize=12.5, fontweight='bold')
ax_pr.set_xlabel('Recall (Полнота)', fontsize=11)
ax_pr.set_ylabel('Precision (Точность)', fontsize=11)
ax_pr.set_xlim([-0.02, 1.02])
ax_pr.set_ylim([0.0, 1.05])
ax_pr.grid(True, linestyle='--', alpha=0.5)
ax_pr.legend(loc='lower left', fontsize=9)
ax_roc.plot([0, 1], [0, 1], color='gray', linestyle=':', linewidth=1.4, label='Случайный классификатор (AUC=0.50)')
ax_roc.set_title('Кривая ROC', fontsize=12.5, fontweight='bold')
ax_roc.set_xlabel('False Positive Rate (FPR)', fontsize=11)
ax_roc.set_ylabel('True Positive Rate (TPR)', fontsize=11)
ax_roc.set_xlim([-0.02, 1.02])
ax_roc.set_ylim([0.0, 1.05])
ax_roc.grid(True, linestyle='--', alpha=0.5)
ax_roc.legend(loc='lower right', fontsize=9)
fig_pr_roc.suptitle('PR и ROC кривые для оптимального решающего дерева (в сравнении с базовыми моделями)', fontsize=13.5, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('lab5_1_pr_roc.png', dpi=150, bbox_inches='tight')
plt.close(fig_pr_roc)


print("\nВыводы по работе 5.1:")
print("1. Сравнение базовых моделей:")
print("- Дерево решений по умолчанию выросло до глубины 12 (93 листа) и полностью переобучилось на train "
      "(Train Acc = 1.0000, Train ROC-AUC = 1.0000), из-за чего на тесте его вероятностные метрики резко упали "
      "(ROC-AUC = 0.7144, PR-AUC = 0.5465),")
print("хотя по Accuracy (0.7619) и F1 (0.6207) оно немного обошло логистическую регрессию.")
print("- Логистическая регрессия со стандартными настройками работает стабильнее и без сильного переобучения "
      "(ROC-AUC = 0.8375, PR-AUC = 0.7320), поэтому без настройки гиперпараметров для задачи медицинской диагностики она подходит лучше.")
print(f"2. Оптимизация глубины (max_depth = {best_depth}):")
print(f"- Ограничение глубины до {best_depth} по 10-fold CV устраняет переобучение: CV ROC-AUC достигает пика 0.7686, "
      "а Test ROC-AUC вырастает с 0.7144 до 0.7952 (+0.081), PR-AUC — с 0.5465 до 0.6398 (+0.093).")
print("3. Важность признаков и интерпретация дерева:")
print("- Оптимальное дерево использует всего 3 ключевых медицинских фактора: Glucose (0.6513), BMI (0.2387) и Age (0.1100), "
      "отбрасывая шумные/вторичные признаки (среди которых Insulin и SkinThickness с большим числом нулей).")