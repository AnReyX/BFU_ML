import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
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

def measure_fit_time(model, X_tr, y_tr, repeats=3): # Медианное время обучения по нескольким прогонам
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))

def evaluate_classifier(name, model, X_tr, y_tr, X_te, y_te, cv, repeats=3): # Обучение модели, время обучения, основные метрики
    fit_ms = measure_fit_time(model, X_tr, y_tr, repeats=repeats)
    cv_auc = cross_val_score(model, X_tr, y_tr, cv=cv, scoring='roc_auc').mean()
    y_pred_te = model.predict(X_te)
    y_proba_tr = model.predict_proba(X_tr)[:, 1]
    y_proba_te = model.predict_proba(X_te)[:, 1]

    return {
        'Модель': name,
        'Время (мс)': round(fit_ms, 2),
        'Train ROC-AUC': round(roc_auc_score(y_tr, y_proba_tr), 4),
        'CV ROC-AUC': round(cv_auc, 4),
        'Test Acc': round(accuracy_score(y_te, y_pred_te), 4),
        'Precision': round(precision_score(y_te, y_pred_te), 4),
        'Recall': round(recall_score(y_te, y_pred_te), 4),
        'F1-score': round(f1_score(y_te, y_pred_te), 4),
        'Test ROC-AUC': round(roc_auc_score(y_te, y_proba_te), 4),
        'PR-AUC (AP)': round(average_precision_score(y_te, y_proba_te), 4)
    }, model


# Загрузка датасета diabetes.csv, стратифицированное разделение данных
df = pd.read_csv('diabetes.csv')
X = df.drop(columns=['Outcome'])
y = df['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print(f"Датасет diabetes.csv: {df.shape[0]} строк, {X.shape[1]} признаков")
print(f"Обучающая выборка: {len(X_train)} объектов. Тестовая выборка: {len(X_test)} объектов\n")

# Часть 1. RandomForestClassifier
print("Часть 1, случайный лес (RandomForestClassifier):")

rf_base_metrics, rf_base_model = evaluate_classifier(  # n_jobs=1, чтобы исключить накладные расходы на запуск потоков на малом датасете
    'RandomForest (default)',
    RandomForestClassifier(random_state=42, n_jobs=1),
    X_train, y_train, X_test, y_test, cv
)
print("Базовый RandomForest:")
print(pd.DataFrame([rf_base_metrics]).to_string(index=False))
print("Матрица ошибок (Test):", confusion_matrix(y_test, rf_base_model.predict(X_test)).tolist())

# 1.1. Исследование качества модели от глубины деревьев max_depth:
rf_depths = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20]
rf_depth_rows = []

for d in rf_depths:
    rf = RandomForestClassifier(n_estimators=100, max_depth=d, random_state=42, n_jobs=1)
    cv_auc = cross_val_score(rf, X_train, y_train, cv=cv, scoring='roc_auc').mean()
    rf.fit(X_train, y_train)
    tr_auc = roc_auc_score(y_train, rf.predict_proba(X_train)[:, 1])
    te_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    te_f1 = f1_score(y_test, rf.predict(X_test))
    te_acc = accuracy_score(y_test, rf.predict(X_test))
    rf_depth_rows.append({
        'max_depth': d,
        'Train ROC-AUC': round(tr_auc, 4),
        'CV ROC-AUC': round(cv_auc, 4),
        'Test ROC-AUC': round(te_auc, 4),
        'Test F1': round(te_f1, 4),
        'Test Acc': round(te_acc, 4)
    })

df_rf_depth = pd.DataFrame(rf_depth_rows)
best_rf_depth = int(df_rf_depth.loc[df_rf_depth['CV ROC-AUC'].idxmax(), 'max_depth'])
print("\n1.1. Зависимость качества RandomForest от max_depth:")
print(df_rf_depth.to_string(index=False))
print(f"Оптимальная глубина по 5-fold CV ROC-AUC: max_depth = {best_rf_depth}")

# 1.2. Исследование качества от количества признаков на дерево max_features:
rf_max_feats = list(range(1, X.shape[1] + 1))
rf_feat_rows = []
for mf in rf_max_feats:
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=best_rf_depth, max_features=mf, random_state=42, n_jobs=1
    )
    cv_auc = cross_val_score(rf, X_train, y_train, cv=cv, scoring='roc_auc').mean()
    rf.fit(X_train, y_train)
    tr_auc = roc_auc_score(y_train, rf.predict_proba(X_train)[:, 1])
    te_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    te_f1 = f1_score(y_test, rf.predict(X_test))
    rf_feat_rows.append({
        'max_features': mf,
        'Train ROC-AUC': round(tr_auc, 4),
        'CV ROC-AUC': round(cv_auc, 4),
        'Test ROC-AUC': round(te_auc, 4),
        'Test F1': round(te_f1, 4)
    })

df_rf_feat = pd.DataFrame(rf_feat_rows)
best_rf_mf = int(df_rf_feat.loc[df_rf_feat['CV ROC-AUC'].idxmax(), 'max_features'])
print(f"\n1.2. Зависимость качества RandomForest от max_features; max_depth={best_rf_depth}")
print(df_rf_feat.to_string(index=False))
print(f"Оптимальное число признаков по 5-fold CV ROC-AUC: max_features = {best_rf_mf}")

# 1.3. Исследование качества и времени обучения от числа деревьев n_estimators:
rf_n_estimators_list = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 700]
rf_nest_rows = []
for n_est in rf_n_estimators_list:
    rf = RandomForestClassifier(
        n_estimators=n_est, max_depth=best_rf_depth, max_features=best_rf_mf, random_state=42, n_jobs=1
    )
    fit_ms = measure_fit_time(rf, X_train, y_train, repeats=3)
    cv_auc = cross_val_score(rf, X_train, y_train, cv=cv, scoring='roc_auc').mean()
    te_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    te_f1 = f1_score(y_test, rf.predict(X_test))
    rf_nest_rows.append({
        'n_estimators': n_est,
        'Время обучения (мс)': round(fit_ms, 2),
        'CV ROC-AUC': round(cv_auc, 4),
        'Test ROC-AUC': round(te_auc, 4),
        'Test F1': round(te_f1, 4)
    })

df_rf_nest = pd.DataFrame(rf_nest_rows)
best_rf_nest = int(df_rf_nest.loc[df_rf_nest['CV ROC-AUC'].idxmax(), 'n_estimators'])
print(f"\n1.3. Зависимость качества и времени обучения RandomForest от n_estimators:")
print(df_rf_nest.to_string(index=False))
print(f"Оптимальное число деревьев по CV ROC-AUC: n_estimators = {best_rf_nest}")

# Графики Части 1: max_depth, max_features, n_estimators + время обучения
fig_rf, axes_rf = plt.subplots(1, 3, figsize=(19, 5.5))
fig_rf.suptitle(
    'RandomForestClassifier: исследование гиперпараметров и времени обучения',
    fontsize=14, fontweight='bold', y=1.02
)
ax1 = axes_rf[0]
ax1.plot(df_rf_depth['max_depth'], df_rf_depth['Train ROC-AUC'], 'o-', color='#1f77b4', lw=2.0, label='Train ROC-AUC')
ax1.plot(df_rf_depth['max_depth'], df_rf_depth['CV ROC-AUC'], 's-', color='#2ca02c', lw=2.3, label='CV ROC-AUC (5-fold)')
ax1.plot(df_rf_depth['max_depth'], df_rf_depth['Test ROC-AUC'], '^--', color='#ff7f0e', lw=2.0, label='Test ROC-AUC')
ax1.axvline(best_rf_depth, color='#d62728', linestyle=':', lw=2.0, label=f'Оптимум (depth={best_rf_depth})')
ax1.set_title('1.1. Качество от глубины деревьев (max_depth)', fontsize=11.5, fontweight='bold')
ax1.set_xlabel('max_depth', fontsize=10.5)
ax1.set_ylabel('ROC-AUC', fontsize=10.5)
ax1.set_ylim(0.75, 1.03)
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.legend(loc='lower right', fontsize=8.5)
ax2 = axes_rf[1]
ax2.plot(df_rf_feat['max_features'], df_rf_feat['Train ROC-AUC'], 'o-', color='#1f77b4', lw=2.0, label='Train ROC-AUC')
ax2.plot(df_rf_feat['max_features'], df_rf_feat['CV ROC-AUC'], 's-', color='#2ca02c', lw=2.3, label='CV ROC-AUC (5-fold)')
ax2.plot(df_rf_feat['max_features'], df_rf_feat['Test ROC-AUC'], '^--', color='#ff7f0e', lw=2.0, label='Test ROC-AUC')
ax2.axvline(best_rf_mf, color='#d62728', linestyle=':', lw=2.0, label=f'Оптимум (mf={best_rf_mf})')
ax2.set_title(f'1.2. Качество от max_features (depth={best_rf_depth})', fontsize=11.5, fontweight='bold')
ax2.set_xlabel('max_features (число признаков)', fontsize=10.5)
ax2.set_ylabel('ROC-AUC', fontsize=10.5)
ax2.set_xticks(rf_max_feats)
ax2.set_ylim(0.75, 1.03)
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.legend(loc='lower right', fontsize=8.5)
ax3 = axes_rf[2]
l1, = ax3.plot(df_rf_nest['n_estimators'], df_rf_nest['CV ROC-AUC'], 's-', color='#2ca02c', lw=2.3, label='CV ROC-AUC')
l2, = ax3.plot(df_rf_nest['n_estimators'], df_rf_nest['Test ROC-AUC'], '^--', color='#ff7f0e', lw=2.0, label='Test ROC-AUC')
ax3.set_title('1.3. Качество и время обучения от n_estimators', fontsize=11.5, fontweight='bold')
ax3.set_xlabel('n_estimators (число деревьев)', fontsize=10.5)
ax3.set_ylabel('ROC-AUC', fontsize=10.5, color='#2ca02c')
ax3.set_ylim(0.75, 0.88)
ax3.grid(True, linestyle='--', alpha=0.5)
ax3_t = ax3.twinx()
l3, = ax3_t.plot(
    df_rf_nest['n_estimators'], df_rf_nest['Время обучения (мс)'],
    'd:', color='#9467bd', lw=2.2, label='Время обучения (мс)'
)
ax3_t.set_ylabel('Время обучения (мс)', fontsize=10.5, color='#9467bd')
ax3_t.tick_params(axis='y', labelcolor='#9467bd')
ax3.legend([l1, l2, l3], [ln.get_label() for ln in [l1, l2, l3]], loc='lower right', fontsize=8.5)
plt.tight_layout()
plt.savefig('lab5_2_random_forest_study.png', dpi=150, bbox_inches='tight')
plt.close(fig_rf)

rf_tuned_metrics, rf_tuned_model = evaluate_classifier(
    f'RandomForest (tuned: d={best_rf_depth}, mf={best_rf_mf}, n={best_rf_nest})',
    RandomForestClassifier(
        n_estimators=best_rf_nest, max_depth=best_rf_depth,
        max_features=best_rf_mf, random_state=42, n_jobs=1
    ),
    X_train, y_train, X_test, y_test, cv
)

# Часть 2. Градиентный бустинг XGBoost (ручной подбор гиперпараметров)
print("Часть 2. Градиентный бустинг (XGBClassifier, ручной подбор гиперпараметров)")
xgb_base_metrics, xgb_base_model = evaluate_classifier(
    'XGBoost (default)',
    XGBClassifier(objective='binary:logistic', eval_metric='logloss', random_state=42, n_jobs=1),
    X_train, y_train, X_test, y_test, cv
)

# 2.1. Влияние max_depth
xgb_depth_rows = []
for d in [1, 2, 3, 4, 5, 6, 8]:
    m = XGBClassifier(
        n_estimators=100, max_depth=d, learning_rate=0.05,
        objective='binary:logistic', eval_metric='logloss', random_state=42, n_jobs=1
    )
    t_ms = measure_fit_time(m, X_train, y_train, repeats=3)
    cv_auc = cross_val_score(m, X_train, y_train, cv=cv, scoring='roc_auc').mean()
    te_auc = roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])
    xgb_depth_rows.append({'max_depth': d, 'Время (мс)': round(t_ms, 2), 'CV ROC-AUC': round(cv_auc, 4), 'Test ROC-AUC': round(te_auc, 4)})
df_xgb_depth = pd.DataFrame(xgb_depth_rows)
best_xgb_depth = int(df_xgb_depth.loc[df_xgb_depth['CV ROC-AUC'].idxmax(), 'max_depth'])

# 2.2. Влияние learning_rate
xgb_lr_rows = []
for lr in [0.01, 0.03, 0.05, 0.1, 0.2, 0.3]:
    m = XGBClassifier(
        n_estimators=150, max_depth=best_xgb_depth, learning_rate=lr,
        objective='binary:logistic', eval_metric='logloss', random_state=42, n_jobs=1
    )
    cv_auc = cross_val_score(m, X_train, y_train, cv=cv, scoring='roc_auc').mean()
    m.fit(X_train, y_train)
    te_auc = roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])
    xgb_lr_rows.append({'learning_rate': lr, 'CV ROC-AUC': round(cv_auc, 4), 'Test ROC-AUC': round(te_auc, 4)})
df_xgb_lr = pd.DataFrame(xgb_lr_rows)
best_xgb_lr = float(df_xgb_lr.loc[df_xgb_lr['CV ROC-AUC'].idxmax(), 'learning_rate'])

# 2.3. Влияние n_estimators и время обучения
xgb_nest_rows = []
for n_est in [20, 50, 75, 100, 150, 200, 300, 500]:
    m = XGBClassifier(
        n_estimators=n_est, max_depth=best_xgb_depth, learning_rate=best_xgb_lr,
        objective='binary:logistic', eval_metric='logloss', random_state=42, n_jobs=1
    )
    t_ms = measure_fit_time(m, X_train, y_train, repeats=3)
    cv_auc = cross_val_score(m, X_train, y_train, cv=cv, scoring='roc_auc').mean()
    te_auc = roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])
    xgb_nest_rows.append({'n_estimators': n_est, 'Время (мс)': round(t_ms, 2), 'CV ROC-AUC': round(cv_auc, 4), 'Test ROC-AUC': round(te_auc, 4)})
df_xgb_nest = pd.DataFrame(xgb_nest_rows)
best_xgb_nest = int(df_xgb_nest.loc[df_xgb_nest['CV ROC-AUC'].idxmax(), 'n_estimators'])

# 2.4. Влияние subsample
xgb_sub_rows = []
for sub in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    m = XGBClassifier(
        n_estimators=best_xgb_nest, max_depth=best_xgb_depth, learning_rate=best_xgb_lr,
        subsample=sub, objective='binary:logistic', eval_metric='logloss', random_state=42, n_jobs=1
    )
    cv_auc = cross_val_score(m, X_train, y_train, cv=cv, scoring='roc_auc').mean()
    m.fit(X_train, y_train)
    te_auc = roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])
    xgb_sub_rows.append({'subsample': sub, 'CV ROC-AUC': round(cv_auc, 4), 'Test ROC-AUC': round(te_auc, 4)})
df_xgb_sub = pd.DataFrame(xgb_sub_rows)
best_xgb_sub = float(df_xgb_sub.loc[df_xgb_sub['CV ROC-AUC'].idxmax(), 'subsample'])

# 2.5. Влияние регуляризации reg_alpha (L1) и reg_lambda (L2)
xgb_reg_rows = []
for alpha_val, lam_val in [(0.0, 1.0), (0.1, 1.0), (0.5, 1.0), (1.0, 1.0), (0.5, 5.0), (1.0, 10.0), (5.0, 10.0)]:
    m = XGBClassifier(
        n_estimators=best_xgb_nest, max_depth=best_xgb_depth, learning_rate=best_xgb_lr,
        subsample=best_xgb_sub, reg_alpha=alpha_val, reg_lambda=lam_val,
        objective='binary:logistic', eval_metric='logloss', random_state=42, n_jobs=1
    )
    cv_auc = cross_val_score(m, X_train, y_train, cv=cv, scoring='roc_auc').mean()
    m.fit(X_train, y_train)
    te_auc = roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])
    xgb_reg_rows.append({
        'reg_alpha': alpha_val, 'reg_lambda': lam_val,
        'CV ROC-AUC': round(cv_auc, 4), 'Test ROC-AUC': round(te_auc, 4)
    })
df_xgb_reg = pd.DataFrame(xgb_reg_rows)
best_reg_idx = df_xgb_reg['CV ROC-AUC'].idxmax()
best_xgb_alpha = float(df_xgb_reg.loc[best_reg_idx, 'reg_alpha'])
best_xgb_lambda = float(df_xgb_reg.loc[best_reg_idx, 'reg_lambda'])

# 2.6. Сравнение типов усилителя (booster: gbtree, dart, gblinear)
booster_rows = []
booster_configs = [
    ('gbtree', XGBClassifier(
        booster='gbtree', n_estimators=best_xgb_nest, max_depth=best_xgb_depth,
        learning_rate=best_xgb_lr, subsample=best_xgb_sub, reg_alpha=best_xgb_alpha,
        reg_lambda=best_xgb_lambda, objective='binary:logistic', eval_metric='logloss',
        random_state=42, n_jobs=1
    )),
    ('dart', XGBClassifier(
        booster='dart', n_estimators=best_xgb_nest, max_depth=best_xgb_depth,
        learning_rate=best_xgb_lr, subsample=best_xgb_sub, reg_alpha=best_xgb_alpha,
        reg_lambda=best_xgb_lambda, rate_drop=0.1, objective='binary:logistic',
        eval_metric='logloss', random_state=42, n_jobs=1
    )),
    ('gblinear', XGBClassifier(
        booster='gblinear', n_estimators=best_xgb_nest, learning_rate=0.1,
        reg_alpha=0.01, reg_lambda=1.0, objective='binary:logistic',
        eval_metric='logloss', random_state=42, n_jobs=1
    ))
]
for b_name, b_model in booster_configs:
    b_metrics, _ = evaluate_classifier(f'XGBoost ({b_name})', b_model, X_train, y_train, X_test, y_test, cv)
    booster_rows.append(b_metrics)
df_xgb_boosters = pd.DataFrame(booster_rows)

print("\n2.1. Ручной подбор max_depth (XGBoost, lr=0.05, n=100):")
print(df_xgb_depth.to_string(index=False))
print(f"\n2.2. Ручной подбор learning_rate (depth={best_xgb_depth}, n=150):")
print(df_xgb_lr.to_string(index=False))
print(f"\n2.3. Ручной подбор n_estimators и время обучения (depth={best_xgb_depth}, lr={best_xgb_lr}):")
print(df_xgb_nest.to_string(index=False))
print(f"\n2.4. Влияние subsample (depth={best_xgb_depth}, n={best_xgb_nest}):")
print(df_xgb_sub.to_string(index=False))
print("\n2.5. Влияние L1/L2 регуляризации (reg_alpha, reg_lambda):")
print(df_xgb_reg.to_string(index=False))
print("\n2.6. Сравнение усилителей (booster: gbtree, dart, gblinear):")
print(df_xgb_boosters[['Модель', 'Время (мс)', 'CV ROC-AUC', 'Test Acc', 'F1-score', 'Test ROC-AUC']].to_string(index=False))

xgb_tuned_metrics, xgb_tuned_model = evaluate_classifier(
    f'XGBoost (tuned: d={best_xgb_depth}, lr={best_xgb_lr}, n={best_xgb_nest}, sub={best_xgb_sub})',
    XGBClassifier(
        booster='gbtree', n_estimators=best_xgb_nest, max_depth=best_xgb_depth,
        learning_rate=best_xgb_lr, subsample=best_xgb_sub, reg_alpha=best_xgb_alpha,
        reg_lambda=best_xgb_lambda, objective='binary:logistic', eval_metric='logloss',
        random_state=42, n_jobs=1
    ),
    X_train, y_train, X_test, y_test, cv
)
boost_label = 'XGBoost'

# График части 2: исследование бустинга (max_depth, n_estimators + время, subsample)
fig_xgb, axes_xgb = plt.subplots(1, 3, figsize=(19, 5.5))
fig_xgb.suptitle(
    f'{boost_label}: ручной подбор гиперпараметров и время обучения',
    fontsize=14, fontweight='bold', y=1.02
)
ax_xd = axes_xgb[0]
ax_xd.plot(df_xgb_depth['max_depth'], df_xgb_depth['CV ROC-AUC'], 's-', color='#2ca02c', lw=2.3, label='CV ROC-AUC')
ax_xd.plot(df_xgb_depth['max_depth'], df_xgb_depth['Test ROC-AUC'], '^--', color='#ff7f0e', lw=2.0, label='Test ROC-AUC')
ax_xd.axvline(best_xgb_depth, color='#d62728', linestyle=':', lw=2.0, label=f'Оптимум (depth={best_xgb_depth})')
ax_xd.set_title('2.1. Качество от max_depth (lr=0.05)', fontsize=11.5, fontweight='bold')
ax_xd.set_xlabel('max_depth', fontsize=10.5)
ax_xd.set_ylabel('ROC-AUC', fontsize=10.5)
ax_xd.set_ylim(0.70, 0.88)
ax_xd.grid(True, linestyle='--', alpha=0.5)
ax_xd.legend(loc='lower left', fontsize=8.5)
ax_xn = axes_xgb[1]
ln1, = ax_xn.plot(df_xgb_nest['n_estimators'], df_xgb_nest['CV ROC-AUC'], 's-', color='#2ca02c', lw=2.3, label='CV ROC-AUC')
ln2, = ax_xn.plot(df_xgb_nest['n_estimators'], df_xgb_nest['Test ROC-AUC'], '^--', color='#ff7f0e', lw=2.0, label='Test ROC-AUC')
ax_xn.set_title(f'2.2. Качество и время от n_estimators (d={best_xgb_depth}, lr={best_xgb_lr})', fontsize=11.5, fontweight='bold')
ax_xn.set_xlabel('n_estimators', fontsize=10.5)
ax_xn.set_ylabel('ROC-AUC', fontsize=10.5, color='#2ca02c')
ax_xn.set_ylim(0.75, 0.88)
ax_xn.grid(True, linestyle='--', alpha=0.5)
ax_xn_t = ax_xn.twinx()
ln3, = ax_xn_t.plot(df_xgb_nest['n_estimators'], df_xgb_nest['Время (мс)'], 'd:', color='#9467bd', lw=2.2, label='Время (мс)')
ax_xn_t.set_ylabel('Время обучения (мс)', fontsize=10.5, color='#9467bd')
ax_xn_t.tick_params(axis='y', labelcolor='#9467bd')
ax_xn.legend([ln1, ln2, ln3], [x.get_label() for x in [ln1, ln2, ln3]], loc='lower right', fontsize=8.5)
ax_xs = axes_xgb[2]
ax_xs.plot(df_xgb_sub['subsample'], df_xgb_sub['CV ROC-AUC'], 's-', color='#2ca02c', lw=2.3, label='CV ROC-AUC')
ax_xs.plot(df_xgb_sub['subsample'], df_xgb_sub['Test ROC-AUC'], '^--', color='#ff7f0e', lw=2.0, label='Test ROC-AUC')
ax_xs.axvline(best_xgb_sub, color='#d62728', linestyle=':', lw=2.0, label=f'Оптимум (sub={best_xgb_sub})')
ax_xs.set_title('2.3. Качество от subsample', fontsize=11.5, fontweight='bold')
ax_xs.set_xlabel('subsample (доля выборки на итерацию)', fontsize=10.5)
ax_xs.set_ylabel('ROC-AUC', fontsize=10.5)
ax_xs.set_ylim(0.75, 0.88)
ax_xs.grid(True, linestyle='--', alpha=0.5)
ax_xs.legend(loc='lower right', fontsize=8.5)
plt.tight_layout()
plt.savefig('lab5_2_boosting_study.png', dpi=150, bbox_inches='tight')
plt.close(fig_xgb)

# Часть 3. Итоговое сравнение Random Forest и XGBoost (таблица, ROC/PR кривые)
df_final = pd.DataFrame([rf_base_metrics, rf_tuned_metrics, xgb_base_metrics, xgb_tuned_metrics])
print("Итоговое сравнение моделей: Random Forest vs Boosting")
print(df_final.to_string(index=False))

fig_cmp, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 5.8))
cmp_models = [
    ('RandomForest (default)', rf_base_model, '#1f77b4', '--', 1.8),
    ('RandomForest (tuned)', rf_tuned_model, '#1f77b4', '-', 2.5),
    (f'{boost_label} (default)', xgb_base_model, '#d62728', '--', 1.8),
    (f'{boost_label} (tuned)', xgb_tuned_model, '#d62728', '-', 2.5),
]
for label, model, color, ls, lw in cmp_models:
    probs = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc_v = roc_auc_score(y_test, probs)
    pr_p, pr_r, _ = precision_recall_curve(y_test, probs)
    ap_v = average_precision_score(y_test, probs)

    ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f'{label} (AUC={auc_v:.4f})')
    ax_pr.plot(pr_r, pr_p, color=color, linestyle=ls, linewidth=lw, label=f'{label} (AP={ap_v:.4f})')
ax_roc.plot([0, 1], [0, 1], color='gray', linestyle=':', lw=1.4)
ax_roc.set_title('Сравнение ROC-кривых (Test)', fontsize=12.5, fontweight='bold')
ax_roc.set_xlabel('False Positive Rate (FPR)', fontsize=11)
ax_roc.set_ylabel('True Positive Rate (TPR)', fontsize=11)
ax_roc.grid(True, linestyle='--', alpha=0.5)
ax_roc.legend(loc='lower right', fontsize=9)
ax_pr.axhline(y_test.mean(), color='gray', linestyle=':', lw=1.4)
ax_pr.set_title('Сравнение PR-кривых (Test)', fontsize=12.5, fontweight='bold')
ax_pr.set_xlabel('Recall (Полнота)', fontsize=11)
ax_pr.set_ylabel('Precision (Точность)', fontsize=11)
ax_pr.grid(True, linestyle='--', alpha=0.5)
ax_pr.legend(loc='lower left', fontsize=9)
fig_cmp.suptitle('Сравнение качества ансамблей Random Forest и градиентного бустинга', fontsize=13.5, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('lab5_2_rf_vs_boosting_comparison.png', dpi=150, bbox_inches='tight')
plt.close(fig_cmp)

print("\nВыводы по работе 5.2:")
print(f"1. Random Forest: ограничение глубины до max_depth={best_rf_depth} (вместо None) устраняет "
      f"полное переобучение (Train ROC-AUC падает с {rf_base_metrics['Train ROC-AUC']:.4f} до {rf_tuned_metrics['Train ROC-AUC']:.4f}) "
      f"и повышает обобщающую способность: CV ROC-AUC вырос с {rf_base_metrics['CV ROC-AUC']:.4f} до {rf_tuned_metrics['CV ROC-AUC']:.4f}, "
      f"а Test ROC-AUC — с {rf_base_metrics['Test ROC-AUC']:.4f} до {rf_tuned_metrics['Test ROC-AUC']:.4f}.")
print(f"2. max_features и n_estimators (Random Forest): оптимальное число признаков max_features={best_rf_mf} "
      "(соответствует классической эвристике sqrt(8) = 2,828...), а качество по n_estimators выходит на плато "
      "уже при 75–150 деревьях при строго линейном росте времени обучения.")
print(f"3. Бустинг ({boost_label}): в отличие от случайного леса, для градиентного бустинга на этом датасете "
      f"лучше всего работают очень неглубокие деревья (max_depth={best_xgb_depth}, рабочий диапазон 1–3) "
      f"с малым шагом learning_rate={best_xgb_lr} и подвыборкой subsample={best_xgb_sub};")
print("увеличение глубины >= 5 быстро приводит к переобучению и падению CV ROC-AUC.")
print(f"4. Итоговое сравнение: оба ансамбля заметно обходят одиночное дерево из лабы 5.1 (Test ROC-AUC 0.7952). "
      f"Настроенный {boost_label} достиг Test ROC-AUC = {xgb_tuned_metrics['Test ROC-AUC']:.4f} и PR-AUC = {xgb_tuned_metrics['PR-AUC (AP)']:.4f} "
      f"(время обучения {xgb_tuned_metrics['Время (мс)']:.1f} мс) против Test ROC-AUC = {rf_tuned_metrics['Test ROC-AUC']:.4f} "
      f"и PR-AUC = {rf_tuned_metrics['PR-AUC (AP)']:.4f}")
print(f"({rf_tuned_metrics['Время (мс)']:.1f} мс) у настроенного Random Forest.")