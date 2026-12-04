import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.model_selection import train_test_split, learning_curve, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error
)


def load_boston_dataframe():
    # Проверяем локальный файл рядом со скриптом
    for fname in ['boston_house_prices.csv', 'boston.csv', 'BostonHousing.csv', 'housing.csv']:
        if os.path.exists(fname):
            with open(fname, 'r', encoding='utf-8', errors='replace') as f:
                first_line = f.readline()
            skip = 1 if first_line.strip().startswith('506,13') else 0
            df_local = pd.read_csv(fname, skiprows=skip)
            df_local.columns = [c.strip().upper() for c in df_local.columns]
            return df_local

    # Внутренний CSV-файл в пакете scikit-learn
    sklearn_csv = os.path.join(
        os.path.dirname(sklearn.__file__), 'datasets', 'data', 'boston_house_prices.csv'
    )
    if os.path.exists(sklearn_csv):
        return pd.read_csv(sklearn_csv, skiprows=1)

    # load_boston (для scikit-learn < 1.2)
    try:
        from sklearn.datasets import load_boston
        boston = load_boston()
        df_old = pd.DataFrame(boston.data, columns=boston.feature_names)
        df_old['MEDV'] = boston.target
        return df_old
    except ImportError:
        pass

    # Загрузка из оригинального репозитория StatLib (CMU)
    data_url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(data_url, sep=r"\s+", skiprows=22, header=None)
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    feature_names = [
        'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
        'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT'
    ]
    df_url = pd.DataFrame(data, columns=feature_names)
    df_url['MEDV'] = target
    return df_url


# Загрузка и краткий обзор датасета Boston Housing
df = load_boston_dataframe()
X = df.drop(columns=['MEDV'])
y = df['MEDV']

print(f"Размер датасета Boston Housing: {df.shape[0]} строк, {df.shape[1]} столбцов")
print(f"Пропущенные значения: {df.isna().sum().sum()}")
print("\nПервые 5 строк датасета:")
print(df.head())
print("\nКраткая статистика целевой переменной MEDV (тыс. $):")
print(y.describe().round(3))

# ЧАСТЬ 1: Кривые обучения для двух моделей
# Модели: LinearRegression (линейная) и RandomForestRegressor (нелинейная)

cv = KFold(n_splits=5, shuffle=True, random_state=42)
train_sizes = np.linspace(0.1, 1.0, 10)
target_r2 = 0.85  # Предлагаемое целевое значение метрики R2
regressors = [
    ('LinearRegression', make_pipeline(StandardScaler(), LinearRegression())),
    ('RandomForestRegressor (n_estimators=100)', RandomForestRegressor(n_estimators=100, random_state=42))
]
fig_lc, axes_lc = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
fig_lc.suptitle(
    'Кривые обучения (метрика R2) для двух моделей-регрессоров на Boston Housing',
    fontsize=14, fontweight='bold', y=1.02
)
lc_summary = {}

for ax, (name, model) in zip(axes_lc, regressors):
    sizes, train_scores, val_scores = learning_curve(
        model, X, y,
        cv=cv,
        scoring='r2',
        train_sizes=train_sizes,
        shuffle=True,
        random_state=42,
        n_jobs=-1
    )
    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)
    lc_summary[name] = {
        'sizes': sizes,
        'train_start': train_mean[0],
        'train_end': train_mean[-1],
        'val_start': val_mean[0],
        'val_end': val_mean[-1]
    }

    ax.plot(sizes, train_mean, 'o-', color='#1f77b4', linewidth=2.2, label='Обучающая выборка (Train R2)')
    ax.fill_between(sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color='#1f77b4')
    ax.plot(sizes, val_mean, 's-', color='#2ca02c', linewidth=2.2, label='Валидация (CV Val R2)')
    ax.fill_between(sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color='#2ca02c')

    # Отрисовка целевого значения метрики
    ax.axhline(
        y=target_r2, color='#d62728', linestyle='--', linewidth=2.0,
        label=f'Целевой показатель (Target R2 = {target_r2:.2f})'
    )
    ax.set_title(name, fontsize=12, fontweight='bold')
    ax.set_xlabel('Размер обучающей выборки (число объектов)', fontsize=11)
    ax.set_ylabel('Коэффициент детерминации (R2)', fontsize=11)
    ax.set_ylim(0.35, 1.05)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='lower right', fontsize=9.5)

plt.tight_layout()
plt.savefig('lab4_learning_curves_r2.png', dpi=150, bbox_inches='tight')
plt.close(fig_lc)

print("\nЧАСТЬ 1: Сводка по кривым обучения (R2):")
for name, stats in lc_summary.items():
    print(f"{name}:")
    print(f"Train R2: {stats['train_start']:.4f} -> {stats['train_end']:.4f}")
    print(f"Val R2: {stats['val_start']:.4f} -> {stats['val_end']:.4f} "
          f"(разрыв на полном train: {stats['train_end'] - stats['val_end']:.4f})")


# Кривая обучения относительно ошибки (RMSE) для RandomForestRegressor
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
sizes_err, train_neg_rmse, val_neg_rmse = learning_curve(
    rf_model, X, y,
    cv=cv,
    scoring='neg_root_mean_squared_error',
    train_sizes=train_sizes,
    shuffle=True,
    random_state=42,
    n_jobs=-1
)

train_rmse_mean = -train_neg_rmse.mean(axis=1)
train_rmse_std = train_neg_rmse.std(axis=1)
val_rmse_mean = -val_neg_rmse.mean(axis=1)
val_rmse_std = val_neg_rmse.std(axis=1)
target_rmse = 3.5  # Целевая ошибка <= 3.5 тыс долларов (около 15% от средней цены)

fig_err, ax_err = plt.subplots(figsize=(9.5, 5.8))
ax_err.plot(sizes_err, train_rmse_mean, 'o-', color='#1f77b4', linewidth=2.3, label='Ошибка на обучении (Train RMSE)')
ax_err.fill_between(sizes_err, train_rmse_mean - train_rmse_std, train_rmse_mean + train_rmse_std, alpha=0.15, color='#1f77b4')
ax_err.plot(sizes_err, val_rmse_mean, 's-', color='#ff7f0e', linewidth=2.3, label='Ошибка на валидации (CV Val RMSE)')
ax_err.fill_between(sizes_err, val_rmse_mean - val_rmse_std, val_rmse_mean + val_rmse_std, alpha=0.15, color='#ff7f0e')
ax_err.axhline(
    y=target_rmse, color='#d62728', linestyle='--', linewidth=2.0,
    label=f'Целевой порог ошибки (Target RMSE = {target_rmse:.1f} тыс. $)'
)
ax_err.set_title('Кривая обучения относительно ошибки (RMSE) — RandomForestRegressor', fontsize=13, fontweight='bold')
ax_err.set_xlabel('Размер обучающей выборки (число объектов)', fontsize=11)
ax_err.set_ylabel('RMSE (тыс. $)', fontsize=11)
ax_err.set_ylim(0.5, 6.2)
ax_err.grid(True, linestyle='--', alpha=0.5)
ax_err.legend(loc='upper right', fontsize=10)
plt.tight_layout()
plt.savefig('lab4_learning_curve_error.png', dpi=150, bbox_inches='tight')
plt.close(fig_err)

print("\nКривая обучения относительно ошибки (RMSE, RandomForestRegressor)")
print(f"Train RMSE: {train_rmse_mean[0]:.3f} -> {train_rmse_mean[-1]:.3f} тыс долларов")
print(f"Val RMSE: {val_rmse_mean[0]:.3f} -> {val_rmse_mean[-1]:.3f} тыс долларов")

# ЧАСТЬ 2 + опциональное задание: LinearRegression, Ridge, Lasso и ElasticNet
# Для корректности штрафов L1/L2, сравнения весов признаков, стандартизируем строго по обучающей выборке (без утечки данных)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
reg_models = {
    'Linear Regression': LinearRegression(),
    'Ridge (alpha=10.0)': Ridge(alpha=10.0, random_state=42),
    'Lasso (alpha=0.2)': Lasso(alpha=0.2, random_state=42),
    'ElasticNet (a=0.2, l1=0.5) *': ElasticNet(alpha=0.2, l1_ratio=0.5, random_state=42)
}
metrics_rows = []
weights_dict = {}

for name, model in reg_models.items():
    model.fit(X_train_scaled, y_train)
    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred_test)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred_test)
    r2_te = r2_score(y_test, y_pred_test)
    r2_tr = r2_score(y_train, y_pred_train)
    mape = mean_absolute_percentage_error(y_test, y_pred_test) * 100
    n_zero = int(np.sum(np.abs(model.coef_) < 1e-6))

    metrics_rows.append({
        'Модель': name,
        'R2 (Train)': round(r2_tr, 4),
        'R2 (Test)': round(r2_te, 4),
        'MSE (Test)': round(mse, 3),
        'RMSE (Test)': round(rmse, 3),
        'MAE (Test)': round(mae, 3),
        'MAPE (Test), %': round(mape, 2),
        'Занулено весов': n_zero
    })
    weights_dict[name] = model.coef_

df_metrics = pd.DataFrame(metrics_rows)
print("\nЧАСТЬ 2: Сравнение метрик LinearRegression, Ridge, Lasso и ElasticNet (*):")
print(df_metrics.to_string(index=False))

# Расчет фактора инфляции дисперсии для количественной оценки мультиколлинеарности
X_std_full = (X - X.mean()) / X.std()
corr_matrix = X.corr()
vif_values = np.diag(np.linalg.inv(X_std_full.corr().values))
df_weights = pd.DataFrame(weights_dict, index=X.columns)
df_weights['Корр. с MEDV'] = [X[col].corr(y) for col in X.columns]
df_weights['VIF'] = vif_values
df_weights_sorted = df_weights.reindex(
    df_weights['Linear Regression'].abs().sort_values(ascending=False).index
)

print("\nТаблица стандартизированных весовых коэффициентов, корреляции и VIF")
print(df_weights_sorted.round(4).to_string())

print("\nПары признаков с сильной коллинеарностью (|r| > 0.70):")
for i in range(len(corr_matrix.columns)):
    for j in range(i + 1, len(corr_matrix.columns)):
        r_val = corr_matrix.iloc[i, j]
        if abs(r_val) > 0.70:
            print(f"{corr_matrix.columns[i]:8s} <-> {corr_matrix.columns[j]:8s} : r = {r_val:+.4f}")


# Визуализируем: тепловая карта корреляций + сравнение весов моделей регуляризации
fig_reg, (ax_corr, ax_w) = plt.subplots(1, 2, figsize=(17, 7), gridspec_kw={'width_ratios': [1.05, 1.15]})

# 1. Матрица корреляций признаков
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
    center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
    cbar_kws={'shrink': 0.8}, annot_kws={'size': 8.5}, ax=ax_corr
)
ax_corr.set_title('Матрица корреляций признаков (выявление коллинеарности)', fontsize=12, fontweight='bold')

# 2. Сравнение стандартизированных весовых коэффициентов
plot_w = df_weights_sorted[['Linear Regression', 'Ridge (alpha=10.0)', 'Lasso (alpha=0.2)', 'ElasticNet (a=0.2, l1=0.5) *']]
plot_w_rev = plot_w.iloc[::-1]  # Самые важные признаки сверху
plot_w_rev.plot(
    kind='barh', ax=ax_w, width=0.78,
    color=['#1f77b4', '#2ca02c', '#d62728', '#9467bd'], edgecolor='black', linewidth=0.4
)
ax_w.axvline(0, color='black', linewidth=1.0)
ax_w.set_title('Сравнение стандартизированных весов моделей регуляризации', fontsize=12, fontweight='bold')
ax_w.set_xlabel('Значение весового коэффициента (стандартизированные признаки)', fontsize=10.5)
ax_w.set_ylabel('Признак', fontsize=10.5)
ax_w.grid(True, axis='x', linestyle='--', alpha=0.5)
ax_w.legend(loc='lower right', fontsize=9.5)

plt.tight_layout()
plt.savefig('lab4_regularization_weights_corr.png', dpi=150, bbox_inches='tight')
plt.close(fig_reg)

# ВЫВОДЫ ПО РАБОТЕ 4
print("\nВЫВОДЫ ПО РАБОТЕ 4:")
print("1. Выбор модели по кривым обучения:")
print("- LinearRegression демонстрирует недообучение (high bias): кривые обучения и валидации быстро сходятся "
      "на низком плато R2 = 0.715–0.742 и не достигают целевого показателя R2 = 0.85. Добавление данных не улучшит модель.")
print("- RandomForestRegressor значительно лучше подходит для Boston Housing: на полной выборке Val R2 = 0.8724 "
      "(превышает цель 0.85), а Val RMSE снижается до 3.226 тыс долларов (ниже целевого порога 3.5 тыс).")
print("- У RandomForest сохраняется зазор между Train (R2 = 0.981, RMSE = 1.257) и Val (R2 = 0.872, RMSE = 3.226), "
      "что указывает на умеренное переобучение (high variance), которое можно снизить ограничением глубины деревьев или расширением датасета.")
print("2. Сравнение регуляризаций (Linear, Ridge, Lasso, ElasticNet):")
print("- LinearRegression и Ridge (alpha=10.0) дают наиболее близкие и высокие значения R2 на тесте (0.7112 и 0.7073), "
      "причем Ridge немного улучшает MAE (3.152 против 3.163) и MAPE (16.39% против 16.52%) за счет стабилизации весов.")
print("- Lasso (alpha=0.2) зануляет 4 признака (INDUS, AGE, RAD, TAX), что упрощает модель, но приводит к небольшому снижению R2 до 0.6804.")
print("- ElasticNet (alpha=0.2, l1_ratio=0.5) сочетает L1 и L2 штрафы, превосходя Lasso по всем тестовым метрикам "
      "(R2 = 0.6860, RMSE = 4.837, MAE = 3.250, MAPE = 16.64%) и аккуратно сжимая группы коррелированных признаков вместо их резкого отбрасывания.")
print("3. Коллинеарность и важность признаков:")
print("- В данных присутствует сильная мультиколлинеарность: пара RAD–TAX (r = +0.91, VIF = 7.48 и 9.01), "
      "а также кластер INDUS–NOX–AGE–DIS (|r| = 0.71–0.77, VIF = 3.1–4.4). Именно из-за коллинеарности OLS назначает RAD положительный вес (+2.09), "
      "несмотря на его отрицательную корреляцию с ценой (r = -0.38).")
print("- Наиболее важные и устойчивые признаки для прогноза цены (MEDV): LSTAT (-3.89, доля малообеспеченного населения), "
      "RM (+2.91, среднее число комнат), DIS (-2.94, удаленность от центров занятости) и PTRATIO (-2.05, нагрузка на учителей). ")
print("Наименее значимые/избыточные (зануляемые Lasso): INDUS, AGE, RAD, TAX.")
