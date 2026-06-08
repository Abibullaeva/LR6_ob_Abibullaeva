# ============================================================
# БЛОК 1: ПОДКЛЮЧЕНИЕ БИБЛИОТЕК
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from collections import Counter

# ============================================================
# БЛОК 2: ГЕНЕРАЦИЯ ДАННЫХ
# make_blobs - создает нормально распределенные кластеры точек
# n_samples=300 - количество точек, n_features=2 - 2 признака (для 2D графика)
# centers=4 - количество центров кластеров, cluster_std=0.8 - разброс
# random_state=42 - фиксация случайности для воспроизводимости
# ============================================================
print("=== ГЕНЕРАЦИЯ ДАННЫХ ===")
X, _ = make_blobs(n_samples=300, n_features=2, centers=4,
                  cluster_std=0.8, random_state=42)

# Преобразование в DataFrame для удобства работы
df = pd.DataFrame(X, columns=['var1', 'var2'])
print("Первые 5 строк данных:")
print(df.head())
print()

# ============================================================
# БЛОК 3: ОПРЕДЕЛЕНИЕ ОПТИМАЛЬНОГО КОЛИЧЕСТВА КЛАСТЕРОВ (МЕТОД ЛОКТЯ)
# Перебираем k от 2 до 10, вычисляем inertia (WCSS)
# Точка изгиба графика показывает оптимальное k
# ============================================================
print("=== ОПРЕДЕЛЕНИЕ ОПТИМАЛЬНОГО k (МЕТОД ЛОКТЯ) ===")
inertias = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(df)
    inertias.append(km.inertia_)

# Построение графика локтя
plt.figure(figsize=(8, 5))
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Количество кластеров (k)')
plt.ylabel('Внутрикластерная сумма квадратов (Inertia)')
plt.title('Метод локтя для выбора оптимального k')
plt.grid(True)
plt.savefig('elbow_plot.png')
plt.show()

optimal_k = 4  # По графику видно изгиб на k=4
print(f"Оптимальное количество кластеров: {optimal_k}\n")

# ============================================================
# БЛОК 4: ОБУЧЕНИЕ МОДЕЛИ K-MEANS
# init='k-means++' - умная инициализация центроидов
# n_init=10 - количество запусков с разными инициализациями
# ============================================================
print("=== ОБУЧЕНИЕ МОДЕЛИ K-MEANS ===")
kmeans = KMeans(n_clusters=optimal_k, init='k-means++',
                n_init=10, random_state=42)
kmeans.fit(df)

# Получение результатов
labels = kmeans.labels_           # Метки кластеров для каждой точки
centroids = kmeans.cluster_centers_  # Координаты центроидов

# ============================================================
# БЛОК 5: ВЫВОД РЕЗУЛЬТАТОВ В КОНСОЛЬ
# ============================================================
print("=== РЕЗУЛЬТАТЫ КЛАСТЕРИЗАЦИИ ===")
print("1. Предсказанные кластеры (первые 10 точек):")
print(labels[:10])
print()

print("2. Координаты центроидов:")
for i, c in enumerate(centroids):
    print(f"   Кластер {i}: ({c[0]:.2f}, {c[1]:.2f})")

print(f"\n3. Внутрикластерная сумма квадратов (inertia): {kmeans.inertia_:.2f}")
print(f"4. Количество итераций для сходимости: {kmeans.n_iter_}")

# Подсчет размера каждого кластера
sizes = Counter(labels)
print("\n5. Размер каждого кластера:")
for i in range(optimal_k):
    print(f"   Кластер {i}: {sizes[i]} точек")
print()

# ============================================================
# БЛОК 6: ВИЗУАЛИЗАЦИЯ КЛАСТЕРОВ (ДИАГРАММА РАССЕЯНИЯ)
# ============================================================
print("=== ВИЗУАЛИЗАЦИЯ КЛАСТЕРОВ ===")
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='var1', y='var2', hue=labels,
                palette='viridis', s=60)
plt.scatter(centroids[:, 0], centroids[:, 1], marker='X',
            c='red', s=200, label='Центроиды')
plt.title('Визуализация кластеров методом K-средних')
plt.xlabel('Признак 1')
plt.ylabel('Признак 2')
plt.legend()
plt.savefig('clusters_visualization.png')
plt.show()

print("\nГрафики сохранены: elbow_plot.png, clusters_visualization.png")
print("=== МИКРОСЕРВИС ЗАВЕРШИЛ РАБОТУ ===")