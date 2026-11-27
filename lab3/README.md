# Лабораторная работа 3: ответы по коду для защиты

Ответы относятся к текущим `prepare_analysis.py` и `clustering_analysis.py`.
Все Python-вставки взяты из этих файлов. Реализованы Gaussian Mixture и Ward.
Если реализации вопроса нет, указано: «Это не учитывалось».
Для частично реализованного вопроса отдельно отмечены отсутствующие действия.
Численные таблицы ниже получены текущим кодом на файлах из `data/`.

## Запуск

Команды выполняются из каталога `lab3`:

```bash
.venv/bin/python prepare_analysis.py
.venv/bin/python clustering_analysis.py
```

Исходный ARFF должен находиться в `data/Rice_Cammeo_Osmancik.arff`.
`prepare_analysis.py` создаёт подготовленные данные и статистики;
`clustering_analysis.py` создаёт метрики, назначения и графики кластеризации.
Имена файлов результатов в ответах обозначают выходы этих скриптов.

## Генерация Word-отчёта

- [build_reports/build_report.py](build_reports/build_report.py) — сборка документа.
- [build_reports/report_results.py](build_reports/report_results.py) — текст и таблицы результатов.

После расчёта результатов полный отчёт можно собрать из Word-образца:

```bash
.venv/bin/python build_reports/build_report.py --template /путь/к/образцу.docx
```

Образец сохраняется в `build_reports/template/Оформление_ЛР2.docx`.
По умолчанию генератор создаёт `Отчёт_ЛР3_Кластеризация.docx` в каталоге `lab3`.
Он выполняет полную сборку из образца и результатов, а не переносит ручные правки
из существующего документа.

## Вопросы по коду

### 1. Где загружается датасет? Как определяются количество объектов, признаков и их типы?

[prepare_analysis.py:73](prepare_analysis.py#L73) — `load_dataset()`.

```python
def load_dataset():
    source = DATA / "Rice_Cammeo_Osmancik.arff"
    records, _ = arff.loadarff(source)
    dataset = pd.DataFrame(records)
    labels = dataset.pop("Class").str.decode("utf-8")
    features = dataset[FEATURES].astype(float)
    assert features.shape == (3810, 7) and features.notna().all().all()

    features.to_csv(DATA / "features_raw.csv", index_label="Row")
    labels.to_frame("Class").to_csv(DATA / "reference_labels.csv", index_label="Row")
    return source, features, labels
```

Файл читается через `arff.loadarff()`. После отделения `Class` проверяется размер
`(3810, 7)`. Число объектов и признаков также записывается в сводку:

[prepare_analysis.py:317](prepare_analysis.py#L317) — `build_summary()`.

```python
        "n": len(features),
        "n_features": features.shape[1],
```

Все семь числовых столбцов приводятся к `float` через `astype(float)`.
Отдельное определение исходных типов столбцов не учитывалось.

### 2. Где формируется набор признаков? Какие столбцы исключены и почему?

[prepare_analysis.py:44](prepare_analysis.py#L44).

```python
REMOVED_FEATURES = ["Convex_Area", "Perimeter"]
RETAINED = [feature for feature in FEATURES if feature not in REMOVED_FEATURES]
```

Из числовых признаков явно исключены `Convex_Area` и `Perimeter`.
`Class` отделяется раньше, при загрузке. В кластеризации остаются `Area`,
`Major_Axis_Length`, `Minor_Axis_Length`, `Eccentricity`, `Extent`.
Для проверки избыточности код вычисляет корреляции Пирсона:

[prepare_analysis.py:139](prepare_analysis.py#L139) — `analyze_feature_dependencies()`.

```python
    correlations = features.corr()
    correlations.to_csv(RESULTS / "correlations_pearson.csv", index_label="Feature")

    correlation_pairs = pd.DataFrame([
        {"Feature_1": first, "Feature_2": second, "Pearson": correlations.loc[first, second]}
        for first, second in combinations(FEATURES, 2)
    ])
    correlation_pairs["Abs_Pearson"] = correlation_pairs["Pearson"].abs()
    correlation_pairs.sort_values("Abs_Pearson", ascending=False).to_csv(
        RESULTS / "correlation_pairs.csv", index=False,
    )
```

В полученной таблице `correlation_pairs.csv` корреляция `Area` с `Convex_Area`
равна 0,99894, а `Perimeter` с `Major_Axis_Length` — 0,97188.
При этом список исключений задан вручную: автоматического удаления столбцов
по порогу корреляции в коде нет.

### 3. Где метки классов отделяются от признаков? Как исключено их участие в кластеризации?

[prepare_analysis.py:77](prepare_analysis.py#L77) — `load_dataset()`.

```python
    labels = dataset.pop("Class").str.decode("utf-8")
    features = dataset[FEATURES].astype(float)
```

`pop("Class")` удаляет столбец из таблицы, из которой затем берутся признаки.
Разметка сохраняется отдельно в `data/reference_labels.csv`.
В основном алгоритме сначала выбирается число групп:

[clustering_analysis.py:641](clustering_analysis.py#L641) — `main()`.

```python
    search_results, candidate_labels, mixture_models, ward_tree = search_cluster_counts(
        features, distances,
    )
    selected_counts = select_cluster_counts(search_results)
```

И только затем читается сорт:

[clustering_analysis.py:651](clustering_analysis.py#L651) — `main()`.

```python
    reference_labels = pd.read_csv(DATA / "reference_labels.csv", index_col="Row")["Class"]
    assert reference_labels.index.equals(standardized.index)
    add_external_search_scores(search_results, candidate_labels, reference_labels)
```

Ни `fit(features)`, ни стандартизация, ни подбор k по силуэту не получают `Class`.

### 4. Где проверяются пропуски? Как они обрабатываются?

[prepare_analysis.py:79](prepare_analysis.py#L79) — `load_dataset()`.

```python
    assert features.shape == (3810, 7) and features.notna().all().all()
```

[prepare_analysis.py:319](prepare_analysis.py#L319) — `build_summary()`.

```python
        "missing": int(features.isna().sum().sum()),
```

Проверка `notna().all().all()` требует отсутствия пропусков в признаках.
В сводке дополнительно сохраняется их число. В текущей сводке оно равно 0.
Заполнение или удаление пропусков не учитывалось: при нарушении проверки
срабатывает `assert`. Отдельная проверка пропусков в `Class` не учитывалась.

### 5. Где вычисляются описательные статистики? Что показывает результат?

[prepare_analysis.py:88](prepare_analysis.py#L88) — `save_descriptive_statistics()`.

```python
    descriptive = features.describe().T
    descriptive["variance"] = features.var(ddof=1)
    descriptive["skewness"] = features.skew()
    descriptive.to_csv(RESULTS / "descriptive_statistics.csv", index_label="Feature")
```

`describe()` даёт количество, среднее, стандартное отклонение, минимум,
квартили и максимум. Дополнительно вычисляются дисперсия с `ddof=1` и асимметрия.
Результат сохраняется в `results/descriptive_statistics.csv`.

| Признак    | Среднее | s       | Медиана |
| ----------------- | -------------- | ------- | -------------- |
| Area              | 12667,73       | 1732,37 | 12421,50       |
| Perimeter         | 454,24         | 35,60   | 448,85         |
| Major_Axis_Length | 188,78         | 17,45   | 185,81         |
| Minor_Axis_Length | 86,31          | 5,73    | 86,43          |
| Eccentricity      | 0,8869         | 0,0208  | 0,8891         |
| Convex_Area       | 12952,50       | 1776,97 | 12706,50       |
| Extent            | 0,6619         | 0,0772  | 0,6454         |

По этим значениям видна разница масштабов: площадь измеряется тысячами,
а эксцентриситет и заполненность — долями единицы. Например, у `Area`
среднее выше медианы. Автоматическое текстовое заключение по статистикам
не учитывалось.

### 6. Где строятся гистограммы? Как оцениваются форма распределения и нормальность?

[prepare_analysis.py:256](prepare_analysis.py#L256) — `plot_distributions()`.

```python
def plot_distributions(features):
    figure, axes = plt.subplots(3, 3, figsize=(12, 8))
    for axis, feature in zip(axes.flat, FEATURES):
        axis.hist(features[feature], bins=35, density=True, color="#2878a4", alpha=0.8)
        axis.set_title(NAMES[feature] + " / " + feature, fontsize=10)
        axis.set_ylabel("Плотность")
    for axis in axes.flat[len(FEATURES):]:
        axis.axis("off")
    figure.suptitle("Распределения исходных признаков; n = 3810", fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    savefig(figure, "01_distributions.png")
```

Строится по одной гистограмме для каждого из семи исходных признаков:
35 интервалов, по вертикали плотность. Форма распределения видна на рисунке
`results/01_distributions.png`. Её автоматическая классификация по виду
гистограммы не учитывалась.

Отдельно код вычисляет критерий Шапиро–Уилка:

[prepare_analysis.py:97](prepare_analysis.py#L97) — `save_descriptive_statistics()`.

```python
    normality_rows = []
    for feature in FEATURES:
        statistic, p_value = shapiro(features[feature])
        normality_rows.append({"Feature": feature, "W": statistic, "p_value": p_value})
    pd.DataFrame(normality_rows).to_csv(RESULTS / "normality_shapiro.csv", index=False)
```

В `normality_shapiro.csv` сохраняются W и p-value. Автоматическое решение
«нормально / ненормально» по заданному уровню значимости не учитывалось.

### 7. Где оценивается информационная значимость признаков? Как она влияет на их состав?

Это не учитывалось.

### 8. Где выявляются выбросы? Как реализовано решение об их обработке?

[prepare_analysis.py:106](prepare_analysis.py#L106) — `analyze_outliers()`.

```python
    first_quartile = features.quantile(0.25)
    third_quartile = features.quantile(0.75)
    interquartile_range = third_quartile - first_quartile
    lower_bounds = first_quartile - 1.5 * interquartile_range
    upper_bounds = third_quartile + 1.5 * interquartile_range
    outlier_flags = features.lt(lower_bounds) | features.gt(upper_bounds)
```

Границы равны Q1 − 1,5·IQR и Q3 + 1,5·IQR. Флаги сохраняются по каждому
признаку и по строке:

[prepare_analysis.py:121](prepare_analysis.py#L121) — `analyze_outliers()`.

```python
    row_flags = outlier_flags.add_prefix("IQR_")
    row_flags["Any"] = outlier_flags.any(axis=1)
    row_flags.to_csv(RESULTS / "outlier_flags.csv", index_label="Row")
```

В текущем результате отмечено 85 объектов хотя бы по одному признаку.
Основная кластеризация использует все 3810 строк. В отдельном эксперименте
помеченные строки исключаются и масштабирование обучается заново:

[clustering_analysis.py:350](clustering_analysis.py#L350) — `analyze_outlier_sensitivity()`.

```python
    outlier_flags = pd.read_csv(RESULTS / "outlier_flags.csv", index_col="Row")
    clean_mask = ~outlier_flags["Any"].to_numpy()
    clean_features = StandardScaler().fit_transform(raw_features.loc[clean_mask, RETAINED])
    clean_distances = cdist(clean_features, clean_features)
```

Так проверяется влияние исключения IQR-выбросов; основная выборка не обрезается.

### 9. Где выполняется стандартизация? Какой преобразователь выбран?

[prepare_analysis.py:173](prepare_analysis.py#L173) — `standardize_features()`.

```python
    scaler = StandardScaler()
    standardized = pd.DataFrame(
        scaler.fit_transform(features), columns=FEATURES, index=features.index,
    )
```

Используется `StandardScaler`. По последующим проверкам видно требуемое
свойство преобразования: средние должны стать близки к 0, стандартные
отклонения с `ddof=0` — к 1. Это делает масштаб числовых столбцов сопоставимым
перед вычислением евклидовых расстояний. Сравнение разных преобразователей
масштаба не учитывалось.

### 10. Какие столбцы масштабируются? Как проверяется преобразование?

[prepare_analysis.py:78](prepare_analysis.py#L78) — `load_dataset()`.

```python
    features = dataset[FEATURES].astype(float)
```

На `fit_transform(features)` передаются все семь столбцов из `FEATURES`.
Пять выбранных признаков берутся из уже стандартизированной таблицы:

[prepare_analysis.py:177](prepare_analysis.py#L177) — `standardize_features()`.

```python
    standardized.to_csv(DATA / "features_standardized_all.csv", index_label="Row")
    standardized[RETAINED].to_csv(
        DATA / "features_standardized_reduced.csv", index_label="Row",
    )
```

[prepare_analysis.py:190](prepare_analysis.py#L190) — `standardize_features()`.

```python
    assert np.allclose(standardized.mean(), 0, atol=1e-12)
    assert np.allclose(standardized.std(ddof=0), 1)
    assert np.allclose(standardized.corr(), features.corr())
    return standardized
```

Проверяются нулевые средние, единичные стандартные отклонения и сохранение
корреляций. Средние и масштабы преобразователя записываются в `results/scaling.csv`.

### 11. Где строится матрица диаграмм рассеивания? Какие признаки используются?

[prepare_analysis.py:223](prepare_analysis.py#L223) — `scatter_matrix()`.

```python
    for row, y_feature in enumerate(features):
        for column, x_feature in enumerate(features):
            axis = axes[row, column]
            if row == column:
                axis.hist(features[x_feature], bins=35, color="#2878a4", alpha=0.85)
            else:
                axis.scatter(
                    features[x_feature], features[y_feature], s=3, alpha=0.16,
                    color="#196b98", edgecolors="none", rasterized=True,
                )
```

На диагонали находятся гистограммы, вне диагонали — попарные диаграммы точек.
Используемые наборы видны в вызовах:

[prepare_analysis.py:300](prepare_analysis.py#L300) — `plot_preparation_results()`.

```python
    scatter_matrix(standardized, "04_scatter_all.png", "Все семь стандартизированных признаков")
    scatter_matrix(
        standardized[RETAINED], "05_scatter_reduced.png",
        "Пять признаков после удаления Convex_Area и Perimeter",
    )
    first_components = pd.DataFrame(pca_scores[:, :3], columns=["PC1", "PC2", "PC3"])
    scatter_matrix(
        first_components, "06_scatter_pca_diagnostic.png",
        "Диагностическая проекция PCA: первые три компоненты всех семи признаков",
    )
```

Получаются три матрицы: все семь стандартизированных признаков, пять
оставленных признаков и первые три компоненты диагностической PCA.

### 12. Какие визуализации служат для выбора методов? Какие особенности структуры учитываются?

[prepare_analysis.py:300](prepare_analysis.py#L300) — `plot_preparation_results()`.

```python
    scatter_matrix(standardized, "04_scatter_all.png", "Все семь стандартизированных признаков")
    scatter_matrix(
        standardized[RETAINED], "05_scatter_reduced.png",
        "Пять признаков после удаления Convex_Area и Perimeter",
    )
```

Для просмотра структуры код сохраняет `04_scatter_all.png` и
`05_scatter_reduced.png`. Это конкретные визуализации, которые можно показать.
GMM и Ward заданы явно в `search_cluster_counts()`.
Автоматическая оценка формы и плотности облаков с выбором метода по рисункам
не учитывалась.

### 13. Где создаются модели двух методов? Какие параметры заданы явно?

[clustering_analysis.py:46](clustering_analysis.py#L46) — `create_gmm()`.

```python
def create_gmm(cluster_count, random_state=SEED, covariance_type="full"):
    """Создать GMM с одинаковыми настройками для всех экспериментов."""
    return GaussianMixture(
        n_components=cluster_count,
        covariance_type=covariance_type,
        n_init=10,
        init_params="kmeans",
        random_state=random_state,
        max_iter=1000,
        tol=1e-4,
        reg_covar=1e-6,
    )
```

В основном поиске GMM использует `covariance_type="full"` по умолчанию
фабрики. Для Ward строится полная иерархия:

[clustering_analysis.py:106](clustering_analysis.py#L106) — `search_cluster_counts()`.

```python
    ward_tree = linkage(features, method="ward", metric="euclidean")
    np.save(RESULTS / "ward_linkage.npy", ward_tree)
```

Дополнительно используется реализация scikit-learn для проверки совпадения среза:

[clustering_analysis.py:645](clustering_analysis.py#L645) — `main()`.

```python
    ward_check = AgglomerativeClustering(
        n_clusters=selected_counts["Ward"], linkage="ward", metric="euclidean",
    ).fit_predict(features)
    assert adjusted_rand_score(ward_check, candidate_labels["Ward", selected_counts["Ward"]]) == 1
```

### 14. Где запускается кластеризация и извлекаются метки? Какова их размерность?

[clustering_analysis.py:112](clustering_analysis.py#L112) — `search_cluster_counts()`.

```python
    for cluster_count in CLUSTER_COUNTS:
        mixture_model = create_gmm(cluster_count).fit(features)
        if not mixture_model.converged_:
            raise RuntimeError(f"EM не сошёлся при k = {cluster_count}")
        labels_for_count = {
            "GMM": mixture_model.predict(features),
            "Ward": cut_tree(ward_tree, n_clusters=cluster_count).ravel(),
        }
```

GMM обучается через `fit(features)`, метки извлекаются через `predict(features)`.
Ward получает метки среза через `cut_tree(...).ravel()`.
Для каждого метода получается одномерный вектор из 3810 назначений,
соответствующий строкам входной матрицы 3810 × 5.

### 15. Где определяются фактическое число кластеров и размеры групп?

[clustering_analysis.py:245](clustering_analysis.py#L245) — `evaluate_partitions()`.

```python
        metric_rows.append({
            "Method": method,
            "k": len(np.unique(labels)),
            **internal_metrics,
            **calculate_external_metrics(reference_labels, labels),
            **compactness,
        })
```

Фактическое число непустых групп считается через `len(np.unique(labels))`.
Размеры до перенумерации вычисляются в поиске:

[clustering_analysis.py:122](clustering_analysis.py#L122) — `search_cluster_counts()`.

```python
            cluster_sizes = np.bincount(labels)
            search_rows.append({
                "Method": method,
                "k": cluster_count,
                **metrics,
                "Min_cluster_size": int(cluster_sizes.min()),
                "Max_cluster_size": int(cluster_sizes.max()),
                "EM_iterations": mixture_model.n_iter_ if method == "GMM" else None,
            })
```

В итоговых профилях каждая существующая группа выделяется своей маской,
а число её объектов берётся как `int(cluster_mask.sum())` в
`calculate_cluster_statistics()`. Таблица сохраняется в `results/cluster_profiles.csv`.

### 16. K-means: n_clusters, init, n_init, random_state, центры и inertia_

Это не учитывалось.

### 17. Ward: где заданы способ объединения и метрика?

[clustering_analysis.py:106](clustering_analysis.py#L106) — `search_cluster_counts()`.

```python
    ward_tree = linkage(features, method="ward", metric="euclidean")
```

Используются способ объединения `ward` и евклидова метрика. Те же значения
явно передаются проверочной модели `AgglomerativeClustering`:

[clustering_analysis.py:645](clustering_analysis.py#L645) — `main()`.

```python
    ward_check = AgglomerativeClustering(
        n_clusters=selected_counts["Ward"], linkage="ward", metric="euclidean",
    ).fit_predict(features)
```

### 18. Где строится дендрограмма? Как уровень среза связан с итоговыми группами?

[clustering_analysis.py:464](clustering_analysis.py#L464) — `plot_ward_dendrogram()`.

```python
    cut_height = float((ward_tree[-2, 2] + ward_tree[-1, 2]) / 2)
```

[clustering_analysis.py:483](clustering_analysis.py#L483) — `plot_ward_dendrogram()`.

```python
    dendrogram(
        ward_tree, truncate_mode="lastp", p=25, show_leaf_counts=True,
        link_color_func=branch_color, ax=axis,
    )
    axis.axhline(
        cut_height, color="#aa3333", linestyle="--",
        label=f"Срез на 2 группы: h = {cut_height:.2f}",
    )
    axis.set_xlabel("Укрупнённые ветви; в скобках — число объектов")
    axis.set_ylabel("Высота слияния Ward")
    axis.legend()
    figure.tight_layout()
    savefig(figure, "08_ward_dendrogram.png")
```

Дерево показано в усечённом виде: последние 25 укрупнённых ветвей.
Высота линии — середина между двумя последними высотами слияний, подпись
линии рассчитана на две группы. Фактические метки вычисляются отдельно:

[clustering_analysis.py:116](clustering_analysis.py#L116) — `search_cluster_counts()`.

```python
        labels_for_count = {
            "GMM": mixture_model.predict(features),
            "Ward": cut_tree(ward_tree, n_clusters=cluster_count).ravel(),
        }
```

Параметр `n_clusters` для `cut_tree` берётся из перебора k, а итоговый k —
из максимума силуэта. `cut_height` используется для рисунка, не передаётся
в алгоритм вместо `n_clusters`.

### 19. DBSCAN: eps, min_samples, метрика и пространство признаков

Это не учитывалось.

### 20. DBSCAN: выделение шумовых объектов и расчёт их доли

Это не учитывалось.

### 21. GMM: n_components, covariance_type, random_state и проверка сходимости

[clustering_analysis.py:46](clustering_analysis.py#L46) — `create_gmm()`.

```python
def create_gmm(cluster_count, random_state=SEED, covariance_type="full"):
    """Создать GMM с одинаковыми настройками для всех экспериментов."""
    return GaussianMixture(
        n_components=cluster_count,
        covariance_type=covariance_type,
        n_init=10,
        init_params="kmeans",
        random_state=random_state,
        max_iter=1000,
        tol=1e-4,
        reg_covar=1e-6,
    )
```

В фабрике заданы число компонент, тип ковариации, seed, десять инициализаций,
порог остановки, предел итераций и регуляризация. Сходимость проверяется явно:

[clustering_analysis.py:113](clustering_analysis.py#L113) — `search_cluster_counts()`.

```python
        mixture_model = create_gmm(cluster_count).fit(features)
        if not mixture_model.converged_:
            raise RuntimeError(f"EM не сошёлся при k = {cluster_count}")
```

Число итераций берётся из `n_iter_`. В эксперименте с типом ковариаций
`n_components` фиксировано на 2, и `converged_` проверяется для каждого варианта.

### 22. Где получаются вероятности принадлежности GMM? Как получены итоговые метки?

[clustering_analysis.py:267](clustering_analysis.py#L267) — `save_assignments_with_probabilities()`.

```python
def save_assignments_with_probabilities(assignments, mixture_model, features, component_order):
    """Добавить вероятности GMM рядом с её метками и сохранить назначения."""
    probabilities = mixture_model.predict_proba(features)[:, component_order]
    column_position = assignments.columns.get_loc("GMM_silhouette") + 1
    for cluster_index in range(mixture_model.n_components):
        assignments.insert(
            column_position, f"GMM_probability_C{cluster_index + 1}",
            probabilities[:, cluster_index],
        )
        column_position += 1
    assignments.insert(column_position, "GMM_max_probability", probabilities.max(axis=1))
    assignments.to_csv(RESULTS / "assignments.csv", index_label="Row")
```

Матрица `predict_proba()` содержит по вероятности для каждой компоненты:
при двух компонентах её размерность 3810 × 2. В таблицу попадают обе
вероятности и максимальная вероятность объекта.

Жёсткие метки в нашей программе берутся вызовом `mixture_model.predict(features)`
в `search_cluster_counts()` — ручного вычисления меток через `argmax` здесь нет.
Номера групп затем упорядочиваются по средней площади:

[clustering_analysis.py:60](clustering_analysis.py#L60) — `order_cluster_labels()`.

```python
def order_cluster_labels(cluster_labels, grain_area):
    """Пронумеровать группы от 1 по средней площади зерна, без учёта сорта."""
    component_order = sorted(
        np.unique(cluster_labels),
        key=lambda cluster: grain_area[cluster_labels == cluster].mean(),
    )
    label_mapping = {
        old_label: new_label
        for new_label, old_label in enumerate(component_order, start=1)
    }
    ordered_labels = np.array([label_mapping[label] for label in cluster_labels])
    return ordered_labels, component_order
```

Тот же `component_order` переставляет столбцы вероятностей, чтобы C1 и C2
соответствовали итоговой нумерации. Сорт при этом не используется.

### 23. Где перебирается число кластеров или компонент? Какие значения и файлы результатов?

[clustering_analysis.py:39](clustering_analysis.py#L39).

```python
CLUSTER_COUNTS = range(2, 9)
```

Исследуются k = 2, 3, 4, 5, 6, 7, 8. Цикл в `search_cluster_counts()`
обучает отдельную GMM и делает срез общего дерева Ward для каждого k.

[clustering_analysis.py:112](clustering_analysis.py#L112) — `search_cluster_counts()`.

```python
    for cluster_count in CLUSTER_COUNTS:
        mixture_model = create_gmm(cluster_count).fit(features)
```

[clustering_analysis.py:147](clustering_analysis.py#L147) — `add_external_search_scores()`.

```python
def add_external_search_scores(search_results, candidate_labels, reference_labels):
    """Добавить внешние оценки после фиксации k по внутреннему критерию."""
    for row_index, row in search_results.iterrows():
        labels = candidate_labels[row["Method"], int(row["k"])]
        scores = calculate_external_metrics(reference_labels, labels)
        for metric, value in scores.items():
            search_results.loc[row_index, metric] = value
    search_results.to_csv(RESULTS / "parameter_search.csv", index=False)
```

Для каждого варианта сохраняются внутренние и внешние метрики,
минимальный и максимальный размеры групп, число итераций EM.
Общий результат — `results/parameter_search.csv`.

### 24. Где реализован метод локтя? Что по вертикальной оси и как выбирается k?

Это не учитывалось.

### 25. Где считается силуэт для разных вариантов? Как выбирается лучший?

[clustering_analysis.py:74](clustering_analysis.py#L74) — `calculate_internal_metrics()`.

```python
def calculate_internal_metrics(features, cluster_labels, distances):
    """Вернуть внутренние метрики и точный силуэт каждого объекта."""
    silhouettes = silhouette_samples(distances, cluster_labels, metric="precomputed")
    metrics = {
        "Silhouette": float(silhouettes.mean()),
        "Calinski_Harabasz": float(calinski_harabasz_score(features, cluster_labels)),
        "Davies_Bouldin": float(davies_bouldin_score(features, cluster_labels)),
        "Negative_silhouette_percent": float(100 * (silhouettes < 0).mean()),
    }
    return metrics, silhouettes
```

Используется `silhouette_samples()` по заранее вычисленной полной матрице
расстояний, а итоговый коэффициент — `silhouettes.mean()`.
Подвыборка для этого расчёта не используется. Функция вызывается для обоих
методов при каждом k в `search_cluster_counts()`.

[clustering_analysis.py:138](clustering_analysis.py#L138) — `select_cluster_counts()`.

```python
def select_cluster_counts(search_results):
    """Для каждого метода выбрать k с максимальным средним силуэтом."""
    selected_counts = {}
    for method, candidates in search_results.groupby("Method"):
        best_row = candidates.loc[candidates["Silhouette"].idxmax()]
        selected_counts[method] = int(best_row["k"])
    return selected_counts
```

Лучший k выбирается отдельно для GMM и Ward по `idxmax()` столбца `Silhouette`.
Значения Calinski–Harabasz и внешние метрики в это правило не входят.

### 26. Где исследуется влияние параметров? Где таблица и график?

[clustering_analysis.py:40](clustering_analysis.py#L40).

```python
COVARIANCE_TYPES = ["full", "tied", "diag", "spherical"]
```

[clustering_analysis.py:408](clustering_analysis.py#L408) — `covariance_experiment()`.

```python
    for covariance_type in COVARIANCE_TYPES:
        model = create_gmm(2, covariance_type=covariance_type).fit(features)
        if not model.converged_:
            raise RuntimeError(f"EM не сошёлся для covariance_type={covariance_type}")
        labels = model.predict(features)
```

Меняется только `covariance_type`; число компонент фиксировано на 2,
остальные параметры берутся из `create_gmm()`.

[clustering_analysis.py:429](clustering_analysis.py#L429) — `covariance_experiment()`.

```python
    effect = pd.DataFrame(experiment_rows)
    effect["Best_silhouette"] = effect["Silhouette"] == effect["Silhouette"].max()
    effect.to_csv(RESULTS / "gmm_covariance_effect.csv", index=False)
    plot_covariance_comparison(effect)
    return effect
```

Полученная таблица текущего запуска:

| Тип    | Компоненты | Силуэт | CH      | ARI    | Итерации |
| --------- | -------------------- | ------------ | ------- | ------ | ---------------- |
| full      | 2                    | 0,3117       | 1930,75 | 0,5400 | 19               |
| tied      | 2                    | 0,3055       | 1671,66 | 0,4092 | 28               |
| diag      | 2                    | 0,3519       | 2408,19 | 0,7043 | 3                |
| spherical | 2                    | 0,3522       | 2397,94 | 0,6902 | 7                |

Код сохраняет её в `results/gmm_covariance_effect.csv`, а
`plot_covariance_comparison()` создаёт `results/12_gmm_parameter_effect.png`.
По силуэту лучшим отмечается `spherical`. ARI с сортами добавляется как внешняя
оценка после обучения всех вариантов. Это отдельный эксперимент; основные
сравнительные метрики и устойчивость рассчитаны для GMM с `full`.

### 27. Как обрабатываются один кластер или случай, когда все объекты — шум?

Это не учитывалось.

### 28. Где считаются внутренние метрики обоих методов? Какие данные передаются?

[clustering_analysis.py:632](clustering_analysis.py#L632) — `main()`.

```python
    standardized = pd.read_csv(DATA / "features_standardized_reduced.csv", index_col="Row")
    raw_features = pd.read_csv(DATA / "features_raw.csv", index_col="Row")
    assert list(standardized.columns) == RETAINED
    assert standardized.index.equals(raw_features.index)
    features = standardized.to_numpy()
    distances = cdist(features, features)
    np.fill_diagonal(distances, 0)
```

Вход — матрица пяти стандартизированных признаков 3810 × 5. `cdist()` создаёт
матрицу евклидовых расстояний 3810 × 3810.

[clustering_analysis.py:235](clustering_analysis.py#L235) — `evaluate_partitions()`.

```python
    for method, labels in partitions.items():
        internal_metrics, silhouettes = calculate_internal_metrics(
            standardized.to_numpy(), labels, distances,
        )
```

`calculate_internal_metrics()` получает числовые признаки, метки данного
метода и полную матрицу расстояний. Силуэт использует расстояния с
`metric="precomputed"`, а Calinski–Harabasz и Davies–Bouldin — признаки и метки.
`Class` во внутренние метрики не передаётся.

### 29. Где вычислены внутрикластерные расстояния и компактность? Как они определены?

[clustering_analysis.py:168](clustering_analysis.py#L168) — `calculate_cluster_statistics()`.

```python
    for cluster in np.unique(labels):
        cluster_mask = labels == cluster
        cluster_points = features[cluster_mask]
        center = cluster_points.mean(axis=0)
        radii = np.linalg.norm(cluster_points - center, axis=1)
        within_distances = distances[np.ix_(cluster_mask, cluster_mask)]
        cluster_size = int(cluster_mask.sum())
        pair_count = cluster_size * (cluster_size - 1) // 2
        pair_distance_sum = within_distances.sum() / 2
        squared_error = float((radii ** 2).sum())
```

`radii` — евклидовы расстояния объектов до среднего вектора группы.
`SSE` — сумма их квадратов. Из подматрицы расстояний берётся сумма,
делится на 2 и на число неупорядоченных пар `nₖ(nₖ−1)/2`.
В профилях сохраняются средний радиус, RMS-радиус и среднее попарное расстояние.

[clustering_analysis.py:219](clustering_analysis.py#L219) — `calculate_cluster_statistics()`.

```python
    compactness = {
        "SSE": total_squared_error,
        "RMS_radius": float(np.sqrt(total_squared_error / len(features))),
        "Mean_intracluster_distance": float(total_pair_distance / total_pair_count),
    }
```

Общий RMS-радиус равен `sqrt(суммарная SSE / n)`. Общая средняя
внутрикластерная дистанция — сумма расстояний всех внутригрупповых пар,
делённая на суммарное число таких пар, а не простое среднее средних по группам.

### 30. Где вычислены расстояния между кластерами? Какие именно используются?

[clustering_analysis.py:206](clustering_analysis.py#L206) — `calculate_cluster_statistics()`.

```python
    for first_cluster, second_cluster in combinations(np.unique(labels), 2):
        between_distances = distances[np.ix_(labels == first_cluster, labels == second_cluster)]
        center_distance = np.linalg.norm(
            cluster_centers[first_cluster] - cluster_centers[second_cluster]
        )
        intercluster_distances.append({
            "Cluster_1": first_cluster,
            "Cluster_2": second_cluster,
            "Centroid_distance": float(center_distance),
            "Mean_intercluster_distance": float(between_distances.mean()),
            "Min_intercluster_distance": float(between_distances.min()),
        })
```

Сохраняются три разных показателя: расстояние между средними векторами,
среднее и минимальное расстояния между объектами разных групп.
Результат записывается в `results/intercluster_distances.csv`.

### 31. Где определены центры? Как они получены для Ward?

[clustering_analysis.py:168](clustering_analysis.py#L168) — `calculate_cluster_statistics()`.

```python
    for cluster in np.unique(labels):
        cluster_mask = labels == cluster
        cluster_points = features[cluster_mask]
        center = cluster_points.mean(axis=0)
```

Для обоих жёстких разбиений центр одинаково определён как средний вектор
объектов группы. Поэтому наличие готового `cluster_centers_` у модели не требуется.
Для GMM дополнительно сохраняются её собственные средние компонент:

[clustering_analysis.py:283](clustering_analysis.py#L283) — `save_gmm_parameters()`.

```python
    means_standardized = mixture_model.means_[component_order]
    means_raw = (
        means_standardized * raw_features[RETAINED].std(ddof=0).to_numpy()
        + raw_features[RETAINED].mean().to_numpy()
    )
```

Это отдельные параметры `means_`, полученные моделью; их не следует
смешивать с обычным средним объектов жёсткого кластера.

### 32. Где считаются внешние метрики? Как учтена произвольная нумерация в Jaccard?

[clustering_analysis.py:86](clustering_analysis.py#L86) — `calculate_external_metrics()`.

```python
def calculate_external_metrics(reference_labels, cluster_labels):
    """Сопоставить разбиение с сортами независимо от номеров кластеров."""
    # sklearn считает упорядоченные пары; деление на 2 даёт неупорядоченные.
    pair_counts = pair_confusion_matrix(reference_labels, cluster_labels).ravel() // 2
    true_negative, false_positive, false_negative, true_positive = pair_counts.tolist()
    jaccard_denominator = true_positive + false_positive + false_negative
    return {
        "Rand": float(rand_score(reference_labels, cluster_labels)),
        "ARI": float(adjusted_rand_score(reference_labels, cluster_labels)),
        "Jaccard_pairs": true_positive / jaccard_denominator,
        "NMI": float(normalized_mutual_info_score(reference_labels, cluster_labels)),
        "TP_pairs": true_positive,
        "FP_pairs": false_positive,
        "FN_pairs": false_negative,
        "TN_pairs": true_negative,
    }
```

Сравниваются `reference_labels` — исходные сорта — и `cluster_labels`
соответствующего метода. Вычисляются Rand, ARI, NMI и Jaccard по парам.
Для Jaccard используются совпадения принадлежности пар одной группе:
`TP / (TP + FP + FN)`. Прямого сравнения номеров кластеров с кодами сортов нет,
поэтому перестановка номеров кластеров не меняет этот показатель.

### 33. Где применяется PCA? Как заданы число компонент и сохранённая дисперсия?

[prepare_analysis.py:198](prepare_analysis.py#L198) — `analyze_pca()`.

```python
    pca = PCA(svd_solver="full")
    scores = pca.fit_transform(standardized)
    component_count = standardized.shape[1]
    variance = pd.DataFrame({
        "Component": np.arange(1, component_count + 1),
        "Explained_ratio": pca.explained_variance_ratio_,
        "Cumulative_ratio": pca.explained_variance_ratio_.cumsum(),
    })
    variance.to_csv(RESULTS / "pca_variance.csv", index=False)
```

`n_components` явно не задаётся: в диагностике рассчитываются все семь
компонент. Для отдельной матрицы рассеивания берутся первые три:

[prepare_analysis.py:305](prepare_analysis.py#L305) — `plot_preparation_results()`.

```python
    first_components = pd.DataFrame(pca_scores[:, :3], columns=["PC1", "PC2", "PC3"])
```

Визуализация готовых кластеров использует другой PCA — по пяти оставленным признакам:

[clustering_analysis.py:393](clustering_analysis.py#L393) — `prepare_visualization_pca()`.

```python
def prepare_visualization_pca(features, row_index):
    """Построить проекцию только для рисунков, не меняя вход кластеризации."""
    pca = PCA(svd_solver="full").fit(features)
    coordinates = pca.transform(features)
    pd.DataFrame(
        coordinates, index=row_index,
        columns=[f"PC{number + 1}" for number in range(features.shape[1])],
    ).to_csv(RESULTS / "pca_for_visualization.csv", index_label="Row")
    return pca, coordinates
```

[clustering_analysis.py:444](clustering_analysis.py#L444) — `build_clustering_summary()`.

```python
        "pca_visualization_explained_first2": float(pca.explained_variance_ratio_[:2].sum()),
```

Доля дисперсии первых двух компонент визуализации равна
81,81%.
Первые три компоненты диагностического PCA семи признаков сохраняют
99,708%.
Автоматический выбор числа компонент по порогу дисперсии не учитывался.

### 34. Где визуализируются кластеры? Как показаны метки, центры и шум? Когда выполнена PCA?

[clustering_analysis.py:594](clustering_analysis.py#L594) — `plot_feature_space()`.

```python
    for row, method in enumerate(["GMM", "Ward"]):
        for axis, (x_feature, y_feature) in zip(axes[row], feature_pairs):
            x_index = RETAINED.index(x_feature)
            y_index = RETAINED.index(y_feature)
            for cluster in [1, 2]:
                cluster_mask = partitions[method] == cluster
                axis.scatter(
                    features[cluster_mask, x_index], features[cluster_mask, y_index],
                    s=6, alpha=0.35, color=CLUSTER_COLORS[cluster - 1], label=f"C{cluster}",
                )
            axis.set_xlabel(NAMES[x_feature] + " (z)")
            axis.set_ylabel(NAMES[y_feature] + " (z)")
            axis.set_title(method)
            axis.legend(markerscale=2)
```

В `plot_feature_space()` цвет задаётся метками C1/C2. Используются пары
площадь / большая ось, площадь / эксцентриситет и малая ось / заполненность.
`plot_pca_projection()` рисует разбиения в координатах PC1 и PC2, известные
сорта и различающиеся назначения методов.

[clustering_analysis.py:522](clustering_analysis.py#L522) — `add_gmm_ellipses()`.

```python
def add_gmm_ellipses(axis, mixture_model, pca, component_order):
    """Показать 90% массы компонент в двумерной проекции PCA."""
    projection = pca.components_[:2]
    for color_index, component in enumerate(component_order):
        projected_covariance = projection @ mixture_model.covariances_[component] @ projection.T
        eigenvalues, eigenvectors = np.linalg.eigh(projected_covariance)
        major_direction = eigenvectors[:, 1]
        angle = np.degrees(np.arctan2(major_direction[1], major_direction[0]))
        center = pca.transform(mixture_model.means_[[component]])[0, :2]
        width, height = 2 * np.sqrt(eigenvalues[::-1] * chi2.ppf(0.9, 2))
        axis.add_patch(Ellipse(
            center, width, height, angle=angle, fill=False,
            color=CLUSTER_COLORS[color_index], linewidth=1.5,
        ))
```

Код показывает эллипсы компонент GMM. Отдельные точки-маркеры центров и
шумовых объектов не учитывались. Основная кластеризация выполняется до PCA
на пяти стандартизированных признаках. PCA применяется к уже использованной
матрице только для изображения; эксперимент ковариаций также получает
исходную пятимерную матрицу, а не координаты PCA.

### 35. Где получены характеристики в исходных единицах? Какие признаки описывают группы?

[clustering_analysis.py:194](clustering_analysis.py#L194) — `calculate_cluster_statistics()`.

```python
        for feature in raw_features.columns:
            standardized_mean = None
            if feature in RETAINED:
                standardized_mean = float(standardized.loc[cluster_mask, feature].mean())
            centers.append({
                "Cluster": cluster,
                "Feature": feature,
                "Mean_raw": float(raw_features.loc[cluster_mask, feature].mean()),
                "Std_raw": float(raw_features.loc[cluster_mask, feature].std()),
                "Mean_z": standardized_mean,
            })
```

Средние и стандартные отклонения берутся из `raw_features`, поэтому
`Mean_raw` и `Std_raw` имеют исходные единицы. `Mean_z` сохраняется только
для пяти признаков, реально вошедших в кластеризацию. Таблица —
`results/cluster_centers.csv`.

Пример полученных центров жёстких групп:

| Метод | Группа | Area     | Major_Axis_Length | Eccentricity |
| ---------- | ------------ | -------- | ----------------- | ------------ |
| GMM        | C1           | 11563,19 | 174,37            | 0,8709       |
| GMM        | C2           | 13747,04 | 202,86            | 0,9025       |
| Ward       | C1           | 11727,03 | 178,99            | 0,8796       |
| Ward       | C2           | 14564,76 | 208,51            | 0,9014       |

По этим рассчитанным значениям C2 у обоих методов имеет большие площадь,
длину большой оси и эксцентриситет, чем C1. В коде также доступны ширина зерна
`Minor_Axis_Length` и заполненность `Extent`. Автоматическое присвоение группам
содержательных названий не учитывалось.

### 36. Где объединены результаты двух методов? Как обосновывается итоговый вывод?

[clustering_analysis.py:259](clustering_analysis.py#L259) — `evaluate_partitions()`.

```python
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    pd.DataFrame(profile_rows).to_csv(RESULTS / "cluster_profiles.csv", index=False)
    pd.DataFrame(center_rows).to_csv(RESULTS / "cluster_centers.csv", index=False)
    pd.DataFrame(distance_rows).to_csv(RESULTS / "intercluster_distances.csv", index=False)
    return metrics, assignments
```

Внутри `evaluate_partitions()` обе разметки проходят один и тот же расчёт.
Колонка `Method` объединяет показатели GMM и Ward в общих таблицах:
метрики, профили, центры и расстояния. Вероятности GMM сохраняются отдельно
в общей таблице назначений `assignments.csv`.

| Метод | Силуэт | CH      | DB     | ARI    | Размеры C1/C2 |
| ---------- | ------------ | ------- | ------ | ------ | -------------------- |
| GMM        | 0,3117       | 1930,75 | 1,2806 | 0,5400 | 1883/1927            |
| Ward       | 0,3142       | 1925,61 | 1,2040 | 0,5251 | 2547/1263            |

Для основного сравнения используется GMM с `covariance_type="full"`.
Согласие самих методов и число различающихся назначений считаются здесь:

[clustering_analysis.py:379](clustering_analysis.py#L379) — `compare_methods()`.

```python
def compare_methods(partitions):
    """Сопоставить номера групп и оценить согласие GMM с Ward."""
    agreement = pd.crosstab(partitions["GMM"], partitions["Ward"])
    row_indices, column_indices = linear_sum_assignment(-agreement.to_numpy())
    matched_count = int(agreement.to_numpy()[row_indices, column_indices].sum())
    assert np.trace(agreement.to_numpy()) == matched_count
    agreement.to_csv(RESULTS / "method_agreement.csv", index_label="GMM_cluster")
    return {
        "method_agreement_ARI": adjusted_rand_score(partitions["GMM"], partitions["Ward"]),
        "method_agreement_matched": matched_count,
        "method_disagreements": len(partitions["GMM"]) - matched_count,
    }
```

В текущем результате методы расходятся для
712 объектов.
Графики строят `plot_cluster_count_search()`, `plot_ward_dendrogram()`,
`plot_silhouette_profiles()`, `plot_pca_projection()` и `plot_feature_space()`.
Устойчивость дополнительно рассчитывает `analyze_stability()`.
Автоматический выбор единственного лучшего метода по совокупности всех этих
показателей не учитывался.
