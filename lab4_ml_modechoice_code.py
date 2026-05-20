import io
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report,
)

warnings.filterwarnings("ignore")

# 1. Настройки проекта
RANDOM_STATE = 42
TEST_SIZE = 0.20

BASE_DIR = Path.cwd()
OUT_DIR = BASE_DIR / "lab4_modechoice_outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.dpi"] = 180
plt.rcParams["font.family"] = "DejaVu Sans"



# 2. Загрузка данных
def load_dataset() -> pd.DataFrame:
    """Загружается открытый датасет Travel Mode Choice из statsmodels."""
    df = sm.datasets.modechoice.load_pandas().data.copy()

    mode_map = {
        1.0: "air",
        2.0: "train",
        3.0: "bus",
        4.0: "car",
    }
    df["mode"] = df["mode"].map(mode_map)
    df["choice"] = df["choice"].astype(int)

    return df


def save_fig(path: Path) -> None:
    """Сохраняет текущий график и закрывает окно matplotlib."""
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


# Загружаем данные в pandas DataFrame.
df = load_dataset()

print("\n==============================")
print("1. ПЕРВИЧНЫЙ АНАЛИЗ ДАННЫХ")
print("==============================")

print("\ndf.head():")
print(df.head())

print("\ndf.info():")
info_buffer = io.StringIO()
df.info(buf=info_buffer)
print(info_buffer.getvalue())

print("\ndf.describe():")
print(df.describe().round(2))

print("\nРазмер датасета:", df.shape)
print("\nТипы данных:")
print(df.dtypes)


# 3. EDA: пропуски, целевая переменная, признаки
num_features = ["ttme", "invc", "invt", "gc", "hinc", "psize"]
cat_features = ["mode"]
target = "choice"
features = cat_features + num_features

missing_table = pd.DataFrame({
    "column": df.columns,
    "missing_count": df.isna().sum().values,
    "missing_share_%": (df.isna().mean().values * 100).round(2),
})

print("\n==============================")
print("2. АНАЛИЗ ПРОПУСКОВ")
print("==============================")
print(missing_table)

class_counts = df[target].value_counts().sort_index()
class_share = (class_counts / len(df) * 100).round(2)

print("\n==============================")
print("3. АНАЛИЗ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ")
print("==============================")
print("Количество объектов по классам:")
print(class_counts)
print("\nДоли классов, %:")
print(class_share)

mode_counts = df["mode"].value_counts().rename_axis("mode").reset_index(name="count")
choice_by_mode = df.groupby("mode")[target].mean().sort_values(ascending=False).reset_index()
choice_by_mode.columns = ["mode", "choice_rate"]

print("\nРаспределение альтернатив транспорта:")
print(mode_counts)

print("\nДоля выбранных альтернатив по виду транспорта:")
print(choice_by_mode.round(3))


# 4. Анализ выбросов
outlier_rows = []
for col in num_features:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = int(((df[col] < lower) | (df[col] > upper)).sum())

    outlier_rows.append({
        "feature": col,
        "Q1": round(q1, 2),
        "Q3": round(q3, 2),
        "IQR": round(iqr, 2),
        "lower_bound": round(lower, 2),
        "upper_bound": round(upper, 2),
        "outliers_count": count,
    })

outlier_df = pd.DataFrame(outlier_rows)

print("\n==============================")
print("4. АНАЛИЗ ВЫБРОСОВ ПО ПРАВИЛУ IQR")
print("==============================")
print(outlier_df)


# 5. Построение графиков EDA
print("\n==============================")
print("5. ПОСТРОЕНИЕ ГРАФИКОВ EDA")
print("==============================")

# 5.1. Распределение целевой переменной.
plt.figure(figsize=(6.5, 4.2))
ax = sns.countplot(data=df, x=target, color="#4C78A8")
ax.set_title("Распределение целевой переменной choice")
ax.set_xlabel("Класс: 0 — не выбран, 1 — выбран")
ax.set_ylabel("Количество наблюдений")
for p in ax.patches:
    ax.annotate(
        f"{int(p.get_height())}",
        (p.get_x() + p.get_width() / 2, p.get_height()),
        ha="center",
        va="bottom",
        fontsize=10,
    )
target_fig = FIG_DIR / "01_target_distribution.png"
save_fig(target_fig)

# 5.2. Распределения числовых признаков.
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, col in zip(axes.flatten(), num_features):
    sns.histplot(df[col], kde=True, ax=ax, color="#4C78A8")
    ax.set_title(f"Распределение {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Частота")
numeric_fig = FIG_DIR / "02_numeric_distributions.png"
plt.tight_layout()
plt.savefig(numeric_fig, bbox_inches="tight")
plt.close()

# 5.3. Распределение вариантов транспорта.
plt.figure(figsize=(7, 4.2))
ax = sns.countplot(data=df, x="mode", order=df["mode"].value_counts().index, color="#4C78A8")
ax.set_title("Распределение альтернатив транспорта")
ax.set_xlabel("Вид транспорта")
ax.set_ylabel("Количество строк-альтернатив")
for p in ax.patches:
    ax.annotate(
        f"{int(p.get_height())}",
        (p.get_x() + p.get_width() / 2, p.get_height()),
        ha="center",
        va="bottom",
        fontsize=10,
    )
mode_fig = FIG_DIR / "03_mode_distribution.png"
save_fig(mode_fig)

# 5.4. Доля выбранных альтернатив по виду транспорта.
plt.figure(figsize=(7, 4.2))
ax = sns.barplot(data=choice_by_mode, x="mode", y="choice_rate", color="#4C78A8")
ax.set_title("Доля выбранных альтернатив по видам транспорта")
ax.set_xlabel("Вид транспорта")
ax.set_ylabel("Доля класса 1")
for p in ax.patches:
    ax.annotate(
        f"{p.get_height():.2f}",
        (p.get_x() + p.get_width() / 2, p.get_height()),
        ha="center",
        va="bottom",
        fontsize=10,
    )
choice_mode_fig = FIG_DIR / "04_choice_rate_by_mode.png"
save_fig(choice_mode_fig)

# 5.5. Тепловая карта корреляций.
corr_df = df[num_features + [target]].corr(numeric_only=True)
plt.figure(figsize=(7.8, 6.2))
ax = sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", center=0)
ax.set_title("Тепловая карта корреляций числовых признаков")
correlation_fig = FIG_DIR / "05_correlation_heatmap.png"
save_fig(correlation_fig)

# 5.6. Boxplot для числовых признаков.
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, col in zip(axes.flatten(), num_features):
    sns.boxplot(y=df[col], ax=ax, color="#4C78A8")
    ax.set_title(f"Boxplot {col}")
    ax.set_ylabel(col)
boxplot_fig = FIG_DIR / "06_boxplots.png"
plt.tight_layout()
plt.savefig(boxplot_fig, bbox_inches="tight")
plt.close()

print("Графики EDA сохранены в папку:", FIG_DIR)


# 6. Предобработка и разделение данных
print("\n==============================")
print("6. ПРЕДОБРАБОТКА ДАННЫХ")
print("==============================")

# individual исключается как идентификатор наблюдения.
X = df[features].copy()
y = df[target].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE,
)

print("Размер X_train:", X_train.shape)
print("Размер X_test:", X_test.shape)
print("Доля класса 1 в y_train:", round(y_train.mean(), 3))
print("Доля класса 1 в y_test:", round(y_test.mean(), 3))

# Для логистической регрессии числовые признаки масштабируются.
preprocess_lr = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_features),
    ]
)

# Для дерева решений и случайного леса масштабирование числовых признаков не требуется.
preprocess_tree = ColumnTransformer(
    transformers=[
        ("num", "passthrough", num_features),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_features),
    ]
)

# 7. Построение и обучение моделей
print("\n==============================")
print("7. ОБУЧЕНИЕ МОДЕЛЕЙ")
print("==============================")

models = {
    "Логистическая регрессия": Pipeline([
        ("preprocess", preprocess_lr),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=RANDOM_STATE,
        )),
    ]),
    "Дерево решений": Pipeline([
        ("preprocess", preprocess_tree),
        ("model", GridSearchCV(
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            param_grid={
                "max_depth": [2, 3, 4, 5, None],
                "min_samples_leaf": [1, 5, 10],
            },
            scoring="f1",
            cv=5,
        )),
    ]),
    "Случайный лес": Pipeline([
        ("preprocess", preprocess_tree),
        ("model", GridSearchCV(
            RandomForestClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            param_grid={
                "n_estimators": [100],
                "max_depth": [3, 5, None],
                "min_samples_leaf": [1, 5, 10],
            },
            scoring="f1",
            cv=5,
        )),
    ]),
}

results = []
fitted_models = {}

for name, model in models.items():
    print(f"\nОбучается модель: {name}")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    model_step = model.named_steps["model"]
    best_params = (
        model_step.best_params_
        if hasattr(model_step, "best_params_")
        else {"max_iter": 1000, "class_weight": "balanced"}
    )

    cm = confusion_matrix(y_test, y_pred)

    results.append({
        "Модель": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
        "Матрица ошибок": cm,
        "Гиперпараметры": best_params,
    })

    fitted_models[name] = model

    print("Лучшие/основные гиперпараметры:", best_params)
    print("Матрица ошибок:")
    print(cm)
    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=3))

metrics_df = pd.DataFrame(results)
metrics_values = metrics_df[[
    "Модель",
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
]].copy()

metrics_values[["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]] = \
    metrics_values[["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]].round(3)

print("\n==============================")
print("8. СРАВНЕНИЕ МЕТРИК")
print("==============================")
print(metrics_values.to_string(index=False))

best_model_name = metrics_df.sort_values(
    ["F1-score", "ROC-AUC"],
    ascending=False,
).iloc[0]["Модель"]

best_model = fitted_models[best_model_name]
best_row = metrics_df[metrics_df["Модель"] == best_model_name].iloc[0]
best_cm = best_row["Матрица ошибок"]

print("\nЛучшая модель:", best_model_name)
print("F1-score:", round(best_row["F1-score"], 3))
print("ROC-AUC:", round(best_row["ROC-AUC"], 3))



# 8. Графики качества моделей
print("\n==============================")
print("9. ПОСТРОЕНИЕ ГРАФИКОВ КАЧЕСТВА")
print("==============================")

# 8.1. Матрица ошибок лучшей модели.
plt.figure(figsize=(5.4, 4.4))
ax = sns.heatmap(
    best_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    xticklabels=["0: не выбран", "1: выбран"],
    yticklabels=["0: не выбран", "1: выбран"],
)
ax.set_title(f"Матрица ошибок: {best_model_name}")
ax.set_xlabel("Прогноз")
ax.set_ylabel("Факт")
confusion_fig = FIG_DIR / "07_confusion_matrix_best.png"
save_fig(confusion_fig)

# 8.2. ROC-кривые всех моделей.
plt.figure(figsize=(6.8, 5.2))
for name, model in fitted_models.items():
    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name}: AUC={auc:.3f}")

plt.plot([0, 1], [0, 1], linestyle="--", label="Случайная модель")
plt.title("ROC-кривые моделей")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(fontsize=8)
roc_fig = FIG_DIR / "08_roc_curves.png"
save_fig(roc_fig)

# 8.3. Сравнение метрик.
metrics_melt = metrics_values.melt(
    id_vars="Модель",
    var_name="Метрика",
    value_name="Значение",
)
plt.figure(figsize=(9, 5.2))
ax = sns.barplot(data=metrics_melt, x="Метрика", y="Значение", hue="Модель")
ax.set_title("Сравнение метрик качества моделей")
ax.set_ylim(0, 1.05)
ax.set_xlabel("Метрика")
ax.set_ylabel("Значение")
plt.legend(fontsize=8, loc="lower right")
metrics_fig = FIG_DIR / "09_metrics_comparison.png"
save_fig(metrics_fig)

print("Графики качества моделей сохранены.")


# 9. Анализ важности признаков
def get_feature_names(pipeline: Pipeline) -> np.ndarray:
    """Возвращает имена признаков после ColumnTransformer."""
    return pipeline.named_steps["preprocess"].get_feature_names_out()


print("\n==============================")
print("10. АНАЛИЗ ВАЖНОСТИ ПРИЗНАКОВ")
print("==============================")

# 9.1. Важность признаков для случайного леса.
rf_model = fitted_models["Случайный лес"]
rf_estimator = rf_model.named_steps["model"].best_estimator_
rf_features = get_feature_names(rf_model)

rf_importance = pd.DataFrame({
    "feature": rf_features,
    "importance": rf_estimator.feature_importances_,
}).sort_values("importance", ascending=False)

rf_importance["feature_clean"] = rf_importance["feature"] \
    .str.replace("num__", "", regex=False) \
    .str.replace("cat__", "", regex=False)

print("\nTop-10 важных признаков по случайному лесу:")
print(rf_importance[["feature_clean", "importance"]].head(10).round(4).to_string(index=False))

# 9.2. Коэффициенты логистической регрессии.
lr_model = fitted_models["Логистическая регрессия"]
lr_features = get_feature_names(lr_model)

lr_coef = pd.DataFrame({
    "feature": lr_features,
    "coefficient": lr_model.named_steps["model"].coef_[0],
})
lr_coef["abs_coefficient"] = np.abs(lr_coef["coefficient"])
lr_coef = lr_coef.sort_values("abs_coefficient", ascending=False)

lr_coef["feature_clean"] = lr_coef["feature"] \
    .str.replace("num__", "", regex=False) \
    .str.replace("cat__", "", regex=False)

print("\nTop-10 коэффициентов логистической регрессии по модулю:")
print(lr_coef[["feature_clean", "coefficient", "abs_coefficient"]].head(10).round(4).to_string(index=False))

# 9.3. График top-10 признаков по случайному лесу.
top_rf = rf_importance.head(10).copy()
plt.figure(figsize=(8, 5.2))
ax = sns.barplot(data=top_rf, x="importance", y="feature_clean", orient="h", color="#4C78A8")
ax.set_title("Top-10 важных признаков по модели случайного леса")
ax.set_xlabel("Важность признака")
ax.set_ylabel("Признак")
importance_fig = FIG_DIR / "10_feature_importance_rf.png"
save_fig(importance_fig)

# 9.4. График коэффициентов логистической регрессии.
top_lr = lr_coef.head(10).copy()
plt.figure(figsize=(8, 5.2))
ax = sns.barplot(data=top_lr, x="coefficient", y="feature_clean", orient="h", color="#4C78A8")
ax.set_title("Top-10 коэффициентов логистической регрессии по модулю")
ax.set_xlabel("Коэффициент")
ax.set_ylabel("Признак")
lrcoef_fig = FIG_DIR / "11_logistic_coefficients.png"
save_fig(lrcoef_fig)

print("Графики важности признаков сохранены.")


# 10. Итоговый вывод в консоль
print("\n==============================")
print("11. ИТОГ")
print("==============================")
print("Датасет: Travel Mode Choice")
print("Тип задачи: бинарная классификация")
print("Целевая переменная: choice")
print("Лучшая модель:", best_model_name)
print("\nМетрики лучшей модели:")
print("Accuracy:", round(best_row["Accuracy"], 3))
print("Precision:", round(best_row["Precision"], 3))
print("Recall:", round(best_row["Recall"], 3))
print("F1-score:", round(best_row["F1-score"], 3))
print("ROC-AUC:", round(best_row["ROC-AUC"], 3))
print("\nПапка с графиками:", FIG_DIR)
