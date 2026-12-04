import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
    roc_curve,
    roc_auc_score
)


def evaluate_models_and_plot(X, y, class_labels, dataset_title, part1_plot_path=None, comparison_plot_path=None):
    # Разделение данных: test_size=0.3 + стратификация
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    models = {
        'Logistic Regression': LogisticRegression(random_state=0),
        'SVM (SVC, rbf)': SVC(probability=True, random_state=0),
        'KNN (k=5)': KNeighborsClassifier(n_neighbors=5)
    }
    trained_info = {}
    metrics_rows = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        ap = average_precision_score(y_test, y_proba)
        roc_auc = roc_auc_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)
        pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_proba)
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        trained_info[name] = {
            'cm': cm,
            'pr_prec': pr_prec,
            'pr_rec': pr_rec,
            'ap': ap,
            'fpr': fpr,
            'tpr': tpr,
            'roc_auc': roc_auc
        }
        metrics_rows.append({
            'Модель': name,
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1-score': round(f1, 4),
            'PR-AUC (AP)': round(ap, 4),
            'ROC-AUC': round(roc_auc, 4)
        })

    # Часть 1 (график, только Logistic Regression): Confusion Matrix + PR + ROC
    if part1_plot_path is not None:
        lr_info = trained_info['Logistic Regression']
        fig1, axes1 = plt.subplots(1, 3, figsize=(16, 4.8))
        fig1.suptitle(
            f'Часть 1. Метрики Logistic Regression — {dataset_title}',
            fontsize=13, fontweight='bold', y=1.02
        )

        # Тепловая карта матрицы ошибок
        sns.heatmap(
            lr_info['cm'], annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=class_labels, yticklabels=class_labels,
            annot_kws={'size': 13, 'weight': 'bold'}, ax=axes1[0]
        )
        axes1[0].set_title('Матрица ошибок (Confusion Matrix)', fontsize=11, fontweight='bold')
        axes1[0].set_xlabel('Предсказанный класс', fontsize=10)
        axes1[0].set_ylabel('Истинный класс', fontsize=10)

        # Кривая Precision-Recall (PR)
        axes1[1].plot(
            lr_info['pr_rec'], lr_info['pr_prec'],
            color='#1f77b4', linewidth=2.3, label=f"AP = {lr_info['ap']:.4f}"
        )
        axes1[1].fill_between(lr_info['pr_rec'], lr_info['pr_prec'], alpha=0.15, color='#1f77b4')
        axes1[1].set_title('Кривая Precision-Recall (PR)', fontsize=11, fontweight='bold')
        axes1[1].set_xlabel('Recall (Полнота)', fontsize=10)
        axes1[1].set_ylabel('Precision (Точность)', fontsize=10)
        axes1[1].set_xlim([-0.02, 1.02])
        axes1[1].set_ylim([0.0, 1.05])
        axes1[1].grid(True, linestyle='--', alpha=0.5)
        axes1[1].legend(loc='lower left', fontsize=10)

        # Кривая ROC
        axes1[2].plot(
            lr_info['fpr'], lr_info['tpr'],
            color='#d62728', linewidth=2.3, label=f"ROC-AUC = {lr_info['roc_auc']:.4f}"
        )
        axes1[2].plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1.5, label='Случайный классификатор')
        axes1[2].set_title('Кривая ROC', fontsize=11, fontweight='bold')
        axes1[2].set_xlabel('False Positive Rate (FPR)', fontsize=10)
        axes1[2].set_ylabel('True Positive Rate (TPR)', fontsize=10)
        axes1[2].set_xlim([-0.02, 1.02])
        axes1[2].set_ylim([0.0, 1.05])
        axes1[2].grid(True, linestyle='--', alpha=0.5)
        axes1[2].legend(loc='lower right', fontsize=10)

        plt.tight_layout()
        plt.savefig(part1_plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig1)

    # Часть 2 (график, сравнение LogReg, SVM, KNN): 3 Confusion Matrices + PR + ROC
    if comparison_plot_path is not None:
        fig2 = plt.figure(figsize=(15, 9.5))
        gs = fig2.add_gridspec(2, 6, height_ratios=[1, 1.15], hspace=0.35, wspace=0.45)
        fig2.suptitle(
            f'Сравнение моделей (Logistic Regression, SVM, KNN) — {dataset_title}',
            fontsize=14, fontweight='bold', y=0.98
        )

        # Верхний ряд: тепловые карты матриц ошибок для всех 3 моделей
        cmaps = ['Blues', 'Greens', 'Oranges']
        for idx, ((name, info), cmap) in enumerate(zip(trained_info.items(), cmaps)):
            ax_cm = fig2.add_subplot(gs[0, idx * 2 : (idx + 1) * 2])
            sns.heatmap(
                info['cm'], annot=True, fmt='d', cmap=cmap, cbar=False,
                xticklabels=class_labels, yticklabels=class_labels,
                annot_kws={'size': 12, 'weight': 'bold'}, ax=ax_cm
            )
            ax_cm.set_title(f'Матрица ошибок:\n{name}', fontsize=11, fontweight='bold')
            ax_cm.set_xlabel('Предсказанный класс', fontsize=9.5)
            ax_cm.set_ylabel('Истинный класс', fontsize=9.5)

        # Нижний ряд слева: объединенная PR-кривая
        ax_pr = fig2.add_subplot(gs[1, 0:3])
        line_colors = ['#1f77b4', '#2ca02c', '#ff7f0e']
        line_styles = ['-', '--', '-.']
        for (name, info), color, ls in zip(trained_info.items(), line_colors, line_styles):
            ax_pr.plot(
                info['pr_rec'], info['pr_prec'],
                color=color, linestyle=ls, linewidth=2.2,
                label=f"{name} (AP = {info['ap']:.4f})"
            )
        ax_pr.set_title('Сравнение кривых Precision-Recall (PR)', fontsize=11.5, fontweight='bold')
        ax_pr.set_xlabel('Recall (Полнота)', fontsize=10.5)
        ax_pr.set_ylabel('Precision (Точность)', fontsize=10.5)
        ax_pr.set_xlim([-0.02, 1.02])
        ax_pr.set_ylim([0.0, 1.05])
        ax_pr.grid(True, linestyle='--', alpha=0.5)
        ax_pr.legend(loc='lower left', fontsize=9.5)

        # Нижний ряд справа: объединенная ROC-кривая
        ax_roc = fig2.add_subplot(gs[1, 3:6])
        for (name, info), color, ls in zip(trained_info.items(), line_colors, line_styles):
            ax_roc.plot(
                info['fpr'], info['tpr'],
                color=color, linestyle=ls, linewidth=2.2,
                label=f"{name} (AUC = {info['roc_auc']:.4f})"
            )
        ax_roc.plot([0, 1], [0, 1], color='gray', linestyle=':', linewidth=1.5, label='Случайная модель (AUC = 0.50)')
        ax_roc.set_title('Сравнение ROC-кривых', fontsize=11.5, fontweight='bold')
        ax_roc.set_xlabel('False Positive Rate (FPR)', fontsize=10.5)
        ax_roc.set_ylabel('True Positive Rate (TPR)', fontsize=10.5)
        ax_roc.set_xlim([-0.02, 1.02])
        ax_roc.set_ylim([0.0, 1.05])
        ax_roc.grid(True, linestyle='--', alpha=0.5)
        ax_roc.legend(loc='lower right', fontsize=9.5)

        plt.savefig(comparison_plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig2)

    return pd.DataFrame(metrics_rows), trained_info


# Датасет Iris (тк пара setosa vs versicolor линейно разделима, результат там идеален для всех моделей,
# поэтому для содержательного анализа метрик и кривых PR/ROC использовалась пара versicolor (0) vs virginica (1))

iris = load_iris()
df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
df_iris['target'] = iris.target
df_vv = df_iris[df_iris['target'].isin([1, 2])].copy()
X_iris = df_vv[iris.feature_names].values
# Перекодируем метки в 0 (versicolor) и 1 (virginica) для стандартных бинарных метрик
y_iris = (df_vv['target'] == 2).astype(int).values

df_metrics_iris, info_iris = evaluate_models_and_plot(
    X_iris, y_iris,
    class_labels=['versicolor (0)', 'virginica (1)'],
    dataset_title='Iris (versicolor vs virginica)',
    part1_plot_path='lab3_2_part1_logreg_iris.png',
    comparison_plot_path='lab3_2_part2_comparison_iris.png'
)

print("ЧАСТЬ 1: Метрики Logistic Regression на Iris (versicolor vs virginica):")
print(df_metrics_iris.iloc[[0]].to_string(index=False))
print("Матрица ошибок Logistic Regression (Iris):")
print(info_iris['Logistic Regression']['cm'])

print("\nЧАСТЬ 2: Сравнение моделей (LogReg, SVM, KNN) на Iris (versicolor vs virginica)")
print(df_metrics_iris.to_string(index=False))

# Дополнительно: анализирование моделей на синтетическом датасете из лабы 3.1 (make_classification, n=1000)
# Позволяет наглядно сравнить модели на большей выборке с плавными PR и ROC кривыми
X_syn, y_syn = make_classification(
    n_samples=1000,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    random_state=1,
    n_clusters_per_class=1
)
df_metrics_syn, info_syn = evaluate_models_and_plot(
    X_syn, y_syn,
    class_labels=['Класс 0', 'Класс 1'],
    dataset_title='Synthetic (make_classification, n=1000)',
    part1_plot_path=None,
    comparison_plot_path='lab3_2_synthetic_comparison.png'
)
print("\nДополнительное сравнение моделей на синтетическом датасете (make_classification)")
print(df_metrics_syn.to_string(index=False))

# ВЫВОДЫ ПО РАБОТЕ 3.2
ir_lr = df_metrics_iris.loc[df_metrics_iris['Модель'] == 'Logistic Regression'].iloc[0]
ir_svm = df_metrics_iris.loc[df_metrics_iris['Модель'] == 'SVM (SVC, rbf)'].iloc[0]
ir_knn = df_metrics_iris.loc[df_metrics_iris['Модель'] == 'KNN (k=5)'].iloc[0]

sy_lr = df_metrics_syn.loc[df_metrics_syn['Модель'] == 'Logistic Regression'].iloc[0]
sy_svm = df_metrics_syn.loc[df_metrics_syn['Модель'] == 'SVM (SVC, rbf)'].iloc[0]
sy_knn = df_metrics_syn.loc[df_metrics_syn['Модель'] == 'KNN (k=5)'].iloc[0]

print("\nВЫВОДЫ ПО РАБОТЕ 3.2")
print("Часть 1 (Logistic Regression на Iris: versicolor vs virginica):")
print(f"Модель показала высокое качество: Precision = {ir_lr['Precision']:.4f} (FP = 0), "
      f"Recall = {ir_lr['Recall']:.4f} (FN = 2), F1 = {ir_lr['F1-score']:.4f}, "
      f"PR-AUC (AP) = {ir_lr['PR-AUC (AP)']:.4f}, ROC-AUC = {ir_lr['ROC-AUC']:.4f}. "
      "PR- и ROC-кривые прижаты к идеальным углам графиков, что подтверждает отличную разделимость вероятностей.")
print("Часть 2 (Сравнение Logistic Regression, SVM и KNN на Iris):")
print(f"SVM (SVC, rbf) и Logistic Regression дали одинаковую матрицу ошибок "
      f"(Accuracy = {ir_svm['Accuracy']:.4f}, F1 = {ir_svm['F1-score']:.4f}), "
      f"но SVM показал более высокие площади под кривыми (PR-AUC = {ir_svm['PR-AUC (AP)']:.4f} против {ir_lr['PR-AUC (AP)']:.4f}; "
      f"ROC-AUC = {ir_svm['ROC-AUC']:.4f} против {ir_lr['ROC-AUC']:.4f}), поэтому SVM - лидер на данном наборе.")
print(f"KNN (k=5) уступил по общей точности и F1 (Accuracy = {ir_knn['Accuracy']:.4f}, F1 = {ir_knn['F1-score']:.4f}, "
      f"Precision = {ir_knn['Precision']:.4f}), хотя обеспечил максимальный Recall = {ir_knn['Recall']:.4f} (FN = 1, но FP = 3).")
print("Дополнительная проверка на синтетическом датасете (make_classification, 1000 объектов): Граница классов здесь нелинейна,")
print(f"поэтому нелинейные модели превзошли логистическую регрессию: "
      f"KNN (k=5) показал лучший F1 = {sy_knn['F1-score']:.4f} и Accuracy = {sy_knn['Accuracy']:.4f}, "
      f"а SVM (SVC, rbf) — лучшие интегральные метрики ранжирования: PR-AUC = {sy_svm['PR-AUC (AP)']:.4f} и ROC-AUC = {sy_svm['ROC-AUC']:.4f} "
      f"(против F1 = {sy_lr['F1-score']:.4f}, PR-AUC = {sy_lr['PR-AUC (AP)']:.4f}, ROC-AUC = {sy_lr['ROC-AUC']:.4f} у Logistic Regression).")
