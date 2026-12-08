import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from scipy.stats import randint, uniform, loguniform
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV,
    cross_val_score
)
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix
)


# 0. Загрузка данных и воспроизводимое разделение (как в 5.1 и 5.2)
df = pd.read_csv('diabetes.csv')
X = df.drop(columns=['Outcome'])
y = df['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Одинаковый бюджет итераций для честного сравнения Random Search и Hyperopt TPE. Используем n_jobs=1 в обоих методах,
# так как TPE выполняется последовательно, что обеспечивает корректное сравнение времени оптимизации.
N_TRIALS = 60
print(f"Датасет diabetes.csv: {df.shape[0]} строк, {X.shape[1]} признаков")
print(f"Обучающая выборка: {len(X_train)}. Тестовая выборка: {len(X_test)}")
print(f"Бюджет оптимизации: {N_TRIALS} итераций, 5-fold StratifiedKFold, метрика = ROC-AUC\n")


def build_model(params): # Создает экземпляр XGBClassifier с заданными гиперпараметрами
    return XGBClassifier(
        booster='gbtree',
        objective='binary:logistic',
        eval_metric='logloss',
        n_estimators=int(params['n_estimators']),
        max_depth=int(params['max_depth']),
        learning_rate=float(params['learning_rate']),
        subsample=float(params['subsample']),
        colsample_bytree=float(params['colsample_bytree']),
        reg_alpha=float(params['reg_alpha']),
        reg_lambda=float(params['reg_lambda']),
        random_state=42,
        n_jobs=1
    )


def evaluate_final_model(label, model, opt_time_sec, cv_roc_auc, X_tr, y_tr, X_te, y_te):
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    y_pred_te = model.predict(X_te)
    y_proba_tr = model.predict_proba(X_tr)[:, 1]
    y_proba_te = model.predict_proba(X_te)[:, 1]
    return {
        'Метод': label,
        'Время подбора (с)': round(opt_time_sec, 3),
        'Время fit (мс)': round(fit_ms, 2),
        'Train ROC-AUC': round(roc_auc_score(y_tr, y_proba_tr), 4),
        'CV ROC-AUC': round(cv_roc_auc, 4),
        'Test Acc': round(accuracy_score(y_te, y_pred_te), 4),
        'Precision': round(precision_score(y_te, y_pred_te), 4),
        'Recall': round(recall_score(y_te, y_pred_te), 4),
        'F1-score': round(f1_score(y_te, y_pred_te), 4),
        'Test ROC-AUC': round(roc_auc_score(y_te, y_proba_te), 4),
        'PR-AUC (AP)': round(average_precision_score(y_te, y_proba_te), 4)
    }, model


# 0. Базовая модель (default) и ручной подбор из 5.2 (для ориентира)
model_name = 'XGBClassifier'
print(f"Этап 0. Ориентиры ИЗ 5.2 ({model_name}: default и ручной подбор)")

base_estimator_default = XGBClassifier(
    objective='binary:logistic', eval_metric='logloss', random_state=42, n_jobs=1
)
manual_params = {
    'n_estimators': 100,
    'max_depth': 2,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.5,
    'reg_lambda': 1.0
}
cv_default = cross_val_score(base_estimator_default, X_train, y_train, cv=cv, scoring='roc_auc').mean()
default_metrics, default_model = evaluate_final_model(
    'Default (без подбора)', base_estimator_default, 0.0, cv_default, X_train, y_train, X_test, y_test
)
manual_estimator = build_model(manual_params)
t0_man = time.perf_counter()
cv_manual = cross_val_score(manual_estimator, X_train, y_train, cv=cv, scoring='roc_auc').mean()
manual_metrics, manual_model = evaluate_final_model(
    'Ручной подбор (Лаб. 5.2)', manual_estimator, 0.0, cv_manual, X_train, y_train, X_test, y_test
)
print(f"Default CV ROC-AUC = {cv_default:.4f} | Test ROC-AUC = {default_metrics['Test ROC-AUC']:.4f}")
print(f"Manual  CV ROC-AUC = {cv_manual:.4f} | Test ROC-AUC = {manual_metrics['Test ROC-AUC']:.4f}\n")

# 1. Подбор гиперпараметров с помощью Random Search (Scikit-Learn)
print(f"Задание 1. Random Search (sklearn.model_selection.RandomizedSearchCV, n_iter={N_TRIALS}):")

rs_estimator = XGBClassifier(
    booster='gbtree', objective='binary:logistic', eval_metric='logloss',
    random_state=42, n_jobs=1
)
param_distributions = {
    'max_depth': randint(1, 9),                  # целые [1, 8]
    'n_estimators': randint(30, 401),            # целые [30, 400]
    'learning_rate': loguniform(0.01, 0.30),     # лог-равномерное [0.01, 0.30]
    'subsample': uniform(0.5, 0.5),              # равномерное [0.5, 1.0]
    'colsample_bytree': uniform(0.5, 0.5),       # равномерное [0.5, 1.0]
    'reg_alpha': loguniform(1e-3, 10.0),         # L1-регуляризация [0.001, 10.0]
    'reg_lambda': loguniform(0.1, 20.0)          # L2-регуляризация [0.1, 20.0]
}
random_search = RandomizedSearchCV(
    estimator=rs_estimator,
    param_distributions=param_distributions,
    n_iter=N_TRIALS,
    scoring='roc_auc',
    cv=cv,
    random_state=42,
    n_jobs=1,
    refit=True,
    return_train_score=False
)
t0_rs = time.perf_counter()
random_search.fit(X_train, y_train)
rs_time_sec = time.perf_counter() - t0_rs
rs_scores_history = np.array(random_search.cv_results_['mean_test_score'], dtype=float)
rs_best_so_far = np.maximum.accumulate(rs_scores_history)
rs_params_raw = random_search.best_params_
rs_best_params = {
    'max_depth': int(rs_params_raw['max_depth']),
    'n_estimators': int(rs_params_raw['n_estimators']),
    'learning_rate': float(rs_params_raw['learning_rate']),
    'subsample': float(rs_params_raw['subsample']),
    'colsample_bytree': float(rs_params_raw.get('colsample_bytree', rs_params_raw.get('max_features', 1.0))),
    'reg_alpha': float(rs_params_raw.get('reg_alpha', 0.0)),
    'reg_lambda': float(rs_params_raw.get('reg_lambda', 1.0))
}

# Собираем историю исследованных значений глубины и learning_rate для визуализации
rs_explored_depth = [int(p['max_depth']) for p in random_search.cv_results_['params']]
rs_explored_lr = [float(p['learning_rate']) for p in random_search.cv_results_['params']]
rs_metrics, rs_model = evaluate_final_model(
    f'Random Search ({N_TRIALS} итер.)',
    build_model(rs_best_params),
    rs_time_sec,
    float(random_search.best_score_),
    X_train, y_train, X_test, y_test
)
print(f"Время оптимизации Random Search: {rs_time_sec:.3f} с ({rs_time_sec / N_TRIALS * 1000:.1f} мс/итер.)")
print(f"Лучший CV ROC-AUC: {random_search.best_score_:.4f} (найден на итерации {int(np.argmax(rs_scores_history)) + 1})")
print("Найденные гиперпараметры (Random Search):")
for k, v in rs_best_params.items():
    print(f"{k:18s}: {v:.5f}" if isinstance(v, float) else f"  {k:18s}: {v}")
print(f"Тестовые метрики: Acc={rs_metrics['Test Acc']:.4f}, F1={rs_metrics['F1-score']:.4f}, "
      f"ROC-AUC={rs_metrics['Test ROC-AUC']:.4f}, PR-AUC={rs_metrics['PR-AUC (AP)']:.4f}\n")

# 2. Подбор гиперпараметров с помощью алгоритма TPE (Hyperopt)
print(f"Задание 2. Hyperopt + tpe (hyperopt.tpe.suggest, max_evals={N_TRIALS}):")

space = {
    'max_depth': hp.quniform('max_depth', 1, 8, 1),
    'n_estimators': hp.quniform('n_estimators', 30, 400, 1),
    'learning_rate': hp.loguniform('learning_rate', np.log(0.01), np.log(0.30)),
    'subsample': hp.uniform('subsample', 0.5, 1.0),
    'colsample_bytree': hp.uniform('colsample_bytree', 0.5, 1.0),
    'reg_alpha': hp.loguniform('reg_alpha', np.log(1e-3), np.log(10.0)),
    'reg_lambda': hp.loguniform('reg_lambda', np.log(0.1), np.log(20.0))
}

def hyperopt_objective(params):
    clean_params = {
        'max_depth': int(params['max_depth']),
        'n_estimators': int(params['n_estimators']),
        'learning_rate': float(params['learning_rate']),
        'subsample': float(params['subsample']),
        'colsample_bytree': float(params['colsample_bytree']),
        'reg_alpha': float(params['reg_alpha']),
        'reg_lambda': float(params['reg_lambda'])
    }
    model = build_model(clean_params)
    cv_score = float(cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=1).mean())
    return {
        'loss': -cv_score,
        'status': STATUS_OK,
        'cv_roc_auc': cv_score,
        'params': clean_params
    }

trials = Trials()
t0_tpe = time.perf_counter()
try:
    fmin(
        fn=hyperopt_objective,
        space=space,
        algo=tpe.suggest,
        max_evals=N_TRIALS,
        trials=trials,
        rstate=np.random.default_rng(42),
        show_progressbar=False
    )
except AttributeError:
    # Совместимость со старыми версиями hyperopt (< 0.2.7)
    trials = Trials()
    fmin(
        fn=hyperopt_objective,
        space=space,
        algo=tpe.suggest,
        max_evals=N_TRIALS,
        trials=trials,
        rstate=np.random.RandomState(42),
        show_progressbar=False
    )
tpe_time_sec = time.perf_counter() - t0_tpe
tpe_scores_history = np.array([t['result']['cv_roc_auc'] for t in trials.trials], dtype=float)
tpe_best_idx = int(np.argmax(tpe_scores_history))
tpe_best_params = trials.trials[tpe_best_idx]['result']['params']
tpe_explored_depth = [t['result']['params']['max_depth'] for t in trials.trials]
tpe_explored_lr = [t['result']['params']['learning_rate'] for t in trials.trials]
tpe_method_label = f'Hyperopt TPE ({N_TRIALS} итер.)'
tpe_best_so_far = np.maximum.accumulate(tpe_scores_history)
tpe_best_cv = float(tpe_scores_history[tpe_best_idx])
tpe_metrics, tpe_model = evaluate_final_model(
    tpe_method_label,
    build_model(tpe_best_params),
    tpe_time_sec,
    tpe_best_cv,
    X_train, y_train, X_test, y_test
)

print(f"Время оптимизации TPE: {tpe_time_sec:.3f} с ({tpe_time_sec / N_TRIALS * 1000:.1f} мс/итер.)")
print(f"Лучший CV ROC-AUC: {tpe_best_cv:.4f} (найден на итерации {tpe_best_idx + 1})")
print("Найденные гиперпараметры (Hyperopt TPE):")
for k, v in tpe_best_params.items():
    print(f"  {k:18s}: {v:.5f}" if isinstance(v, float) else f"  {k:18s}: {v}")
print(f"Тестовые метрики: Acc={tpe_metrics['Test Acc']:.4f}, F1={tpe_metrics['F1-score']:.4f}, "
      f"ROC-AUC={tpe_metrics['Test ROC-AUC']:.4f}, PR-AUC={tpe_metrics['PR-AUC (AP)']:.4f}\n")

# 3. Сравнительный анализ результатов, гиперпараметров и времени
print("Задание 3. Сравнительный анализ методов подбора гиперпараметров:")
df_compare_metrics = pd.DataFrame([default_metrics, manual_metrics, rs_metrics, tpe_metrics])
print("\n3.1. Сводная таблица качества и времени оптимизации:")
print(df_compare_metrics.to_string(index=False))
param_names = ['max_depth', 'n_estimators', 'learning_rate', 'subsample', 'colsample_bytree', 'reg_alpha', 'reg_lambda']
df_compare_params = pd.DataFrame({
    'Гиперпараметр': param_names,
    'Ручной подбор (5.2)': [round(manual_params[k], 4) if isinstance(manual_params[k], float) else manual_params[k] for k in param_names],
    'Random Search': [round(rs_best_params[k], 4) if isinstance(rs_best_params[k], float) else rs_best_params[k] for k in param_names],
    'Hyperopt TPE': [round(tpe_best_params[k], 4) if isinstance(tpe_best_params[k], float) else tpe_best_params[k] for k in param_names]
})
print("\n3.2. Сравнение найденных значений гиперпараметров:")
print(df_compare_params.to_string(index=False))
print("\n3.3. Матрицы ошибок на тестовой выборке:")
for name, mdl in [('Random Search', rs_model), ('Hyperopt TPE', tpe_model)]:
    print(f"{name:15s}: {confusion_matrix(y_test, mdl.predict(X_test)).tolist()}")


# График 1: Сходимость оптимизации + сравнение исследованной области параметров
fig1, axes1 = plt.subplots(1, 3, figsize=(19, 5.6))
fig1.suptitle(
    f'Сравнение Random Search и Hyperopt (TPE) - {model_name} ({N_TRIALS} итераций)',
    fontsize=14, fontweight='bold', y=1.02
)
iters = np.arange(1, N_TRIALS + 1)

# 1.1. Кривые сходимости (Best-so-far CV ROC-AUC)
ax_c = axes1[0]
ax_c.scatter(iters, rs_scores_history, color='#1f77b4', alpha=0.28, s=24, label='Random Search (итерации)')
ax_c.plot(iters, rs_best_so_far, color='#1f77b4', lw=2.5, label=f'Random Search (лучшее={rs_best_so_far[-1]:.4f})')
ax_c.scatter(iters, tpe_scores_history, color='#d62728', alpha=0.28, s=24, marker='s', label='Hyperopt TPE (итерации)')
ax_c.plot(iters, tpe_best_so_far, color='#d62728', lw=2.5, linestyle='--', label=f'Hyperopt TPE (лучшее={tpe_best_so_far[-1]:.4f})')
ax_c.axhline(cv_manual, color='#2ca02c', linestyle=':', lw=2.0, label=f'Ручной подбор 5.2 ({cv_manual:.4f})')
ax_c.set_title('1. Сходимость оптимизации (CV ROC-AUC)', fontsize=11.5, fontweight='bold')
ax_c.set_xlabel('Номер итерации', fontsize=10.5)
ax_c.set_ylabel('5-fold CV ROC-AUC', fontsize=10.5)
ax_c.set_ylim(max(0.65, min(rs_scores_history.min(), tpe_scores_history.min()) - 0.02),
              max(rs_best_so_far[-1], tpe_best_so_far[-1]) + 0.02)
ax_c.grid(True, linestyle='--', alpha=0.5)
ax_c.legend(loc='lower right', fontsize=8.5)

# 1.2. Как методы исследуют пространство (max_depth vs learning_rate)
ax_p = axes1[1]
ax_p.scatter(rs_explored_depth, rs_explored_lr, color='#1f77b4', alpha=0.45, s=45, label='Random Search')
ax_p.scatter(
    np.array(tpe_explored_depth) + 0.14, tpe_explored_lr,
    color='#d62728', alpha=0.55, s=45, marker='s', label='Hyperopt TPE'
)
ax_p.scatter(
    [rs_best_params['max_depth']], [rs_best_params['learning_rate']],
    color='#1f77b4', edgecolors='black', s=170, marker='*', linewidths=1.2, zorder=5, label='Лучшая точка RS'
)
ax_p.scatter(
    [tpe_best_params['max_depth'] + 0.14], [tpe_best_params['learning_rate']],
    color='#d62728', edgecolors='black', s=170, marker='*', linewidths=1.2, zorder=5, label='Лучшая точка TPE'
)
ax_p.set_yscale('log')
ax_p.set_title('2. Исследование пространства (depth vs lr)', fontsize=11.5, fontweight='bold')
ax_p.set_xlabel('max_depth (TPE слегка сдвинут вправо)', fontsize=10.5)
ax_p.set_ylabel('learning_rate (лог. шкала)', fontsize=10.5)
ax_p.set_xticks(range(1, 9))
ax_p.grid(True, linestyle='--', alpha=0.5)
ax_p.legend(loc='upper right', fontsize=8.5)

# 1.3. Сравнение времени оптимизации и качества
ax_t = axes1[2]
methods_bar = ['Random Search', 'Hyperopt TPE']
times_bar = [rs_time_sec, tpe_time_sec]
bars = ax_t.bar(methods_bar, times_bar, color=['#1f77b4', '#d62728'], width=0.5, edgecolor='black', alpha=0.85)
for bar, t_val, cv_val in zip(bars, times_bar, [rs_metrics['CV ROC-AUC'], tpe_metrics['CV ROC-AUC']]):
    ax_t.text(
        bar.get_x() + bar.get_width() / 2, t_val + max(times_bar) * 0.03,
        f'{t_val:.2f} с\n(CV AUC={cv_val:.4f})', ha='center', va='bottom', fontsize=9.5, fontweight='bold'
    )
ax_t.set_title(f'3. Время оптимизации ({N_TRIALS} итераций)', fontsize=11.5, fontweight='bold')
ax_t.set_ylabel('Затраченное время (секунды)', fontsize=10.5)
ax_t.set_ylim(0, max(times_bar) * 1.25)
ax_t.grid(True, axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('lab5_3_optimization_comparison.png', dpi=150, bbox_inches='tight')
plt.close(fig1)

# График 2: Итоговые ROC и PR кривые на тестовой выборке
fig2, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 5.8))
plot_list = [
    ('Default', default_model, '#7f7f7f', ':', 1.8),
    ('Ручной подбор (Лаб. 5.2)', manual_model, '#2ca02c', '-.', 2.0),
    ('Random Search', rs_model, '#1f77b4', '--', 2.3),
    ('Hyperopt TPE', tpe_model, '#d62728', '-', 2.5)
]
for label, mdl, color, ls, lw in plot_list:
    probs = mdl.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc_v = roc_auc_score(y_test, probs)
    pr_p, pr_r, _ = precision_recall_curve(y_test, probs)
    ap_v = average_precision_score(y_test, probs)

    ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f'{label} (AUC={auc_v:.4f})')
    ax_pr.plot(pr_r, pr_p, color=color, linestyle=ls, linewidth=lw, label=f'{label} (AP={ap_v:.4f})')

ax_roc.plot([0, 1], [0, 1], color='black', linestyle=':', lw=1.0, alpha=0.5)
ax_roc.set_title('Сравнение ROC-кривых (Test)', fontsize=12.5, fontweight='bold')
ax_roc.set_xlabel('False Positive Rate (FPR)', fontsize=11)
ax_roc.set_ylabel('True Positive Rate (TPR)', fontsize=11)
ax_roc.grid(True, linestyle='--', alpha=0.5)
ax_roc.legend(loc='lower right', fontsize=9.5)
ax_pr.axhline(y_test.mean(), color='black', linestyle=':', lw=1.0, alpha=0.5)
ax_pr.set_title('Сравнение PR-кривых (Test)', fontsize=12.5, fontweight='bold')
ax_pr.set_xlabel('Recall (Полнота)', fontsize=11)
ax_pr.set_ylabel('Precision (Точность)', fontsize=11)
ax_pr.grid(True, linestyle='--', alpha=0.5)
ax_pr.legend(loc='lower left', fontsize=9.5)
fig2.suptitle('Итоговое качество моделей на тестовой выборке (Default vs Manual vs RS vs TPE)', fontsize=13.5, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('lab5_3_roc_pr_comparison.png', dpi=150, bbox_inches='tight')
plt.close(fig2)


print("\nВыводы по работе 5.3:")
print(f"1. Качество оптимизации (5-fold CV ROC-AUC на X_train):")
print(f"- Default: {default_metrics['CV ROC-AUC']:.4f} | Ручной подбор (5.2): {manual_metrics['CV ROC-AUC']:.4f}")
print(f"- Random Search: {rs_metrics['CV ROC-AUC']:.4f} (Test ROC-AUC = {rs_metrics['Test ROC-AUC']:.4f}, PR-AUC = {rs_metrics['PR-AUC (AP)']:.4f})")
print(f"- Hyperopt TPE:  {tpe_metrics['CV ROC-AUC']:.4f} (Test ROC-AUC = {tpe_metrics['Test ROC-AUC']:.4f}, PR-AUC = {tpe_metrics['PR-AUC (AP)']:.4f})")
print("2. Поведение алгоритмов и найденные гиперпараметры:")
print("- Random Search равномерно и независимо перебирает случайные комбинации, поэтому часть итераций "
      "тратится на явно неудачные глубокие деревья (max_depth = 6–8) и высокие learning_rate.")
print("- Алгоритм TPE (Tree-structured Parzen Estimator) в Hyperopt после начальных случайных попыток строит "
      "вероятностную суррогатную модель и концентрирует поиск в наиболее перспективной зоне ")
print("(неглубокие деревья max_depth = 1–3, умеренный learning_rate, стохастическая подвыборка subsample), "
      "обычно достигая более высокого среднего качества по итерациям.")
print(f"3. Сравнение времени оптимизации ({N_TRIALS} итераций при n_jobs=1):")
print(f"- Random Search: {rs_time_sec:.2f} с | Hyperopt TPE: {tpe_time_sec:.2f} с.")
print("- На время влияет не только накладная стоимость TPE (незначительная), но и средняя сложность "
      "проверяемых деревьев: поскольку TPE быстро смещается в сторону неглубоких и быстрых деревьев ")
print("(max_depth = 1–3), суммарное время TPE может оказаться даже меньше, чем у Random Search, который "
      "равномерно продолжает обучать тяжелые деревья глубины 6–8. При этом Random Search легко распараллеливается "
      "(n_jobs=-1), тогда как TPE по своей природе последователен.")