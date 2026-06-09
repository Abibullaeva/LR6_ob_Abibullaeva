#проверено
# ============================================================
# ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ
# Вариант 1: кластеризация данных методом K-средних (KMeans)
# Данные: 3 параметра
# - Параметр 1: диапазон [0.1; 5]
# - Параметр 2: диапазон [0.1; 3]
# - Параметр 3: значения 10%, 20%, 80%, 90%
# ============================================================

# ============================================================
# БЛОК 1: ПОДКЛЮЧЕНИЕ БИБЛИОТЕК
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from sklearn.cluster import KMeans
from collections import Counter

# ============================================================
# БЛОК 2: ГЕНЕРАЦИЯ ДАННЫХ ПО ВАРИАНТУ 1
# ============================================================
print("=" * 60)
print("ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ - ВАРИАНТ 1 (ОБНОВЛЕННАЯ ВЕРСИЯ)")
print("Кластеризация данных методом K-средних (KMeans)")
print("=" * 60)
print("\n=== БЛОК 2: ГЕНЕРАЦИЯ ДАННЫХ ===")

# Количество записей
n_samples = 300

# Параметр 1: равномерное распределение от 0.1 до 5
param1 = np.random.uniform(0.1, 5.0, n_samples)

# Параметр 2: равномерное распределение от 0.1 до 3
param2 = np.random.uniform(0.1, 3.0, n_samples)

# Параметр 3: категориальный (10%, 20%, 80%, 90%)
# Преобразуем проценты в десятичные дроби для численной обработки
categories = [0.1, 0.2, 0.8, 0.9]  # 10%, 20%, 80%, 90%
param3 = np.random.choice(categories, n_samples)

# Формирование массива M (3 признака)
M = np.column_stack((param1, param2, param3))

# Создание DataFrame для удобства
df = pd.DataFrame(M, columns=['Параметр_1', 'Параметр_2', 'Параметр_3'])

print(f"Сгенерировано {n_samples} записей с 3 параметрами")
print("\nПервые 10 строк сгенерированных данных:")
print(df.head(10))
print("\nСтатистика по данным:")
print(df.describe())
print(f"\nУникальные значения параметра 3: {sorted(df['Параметр_3'].unique())}")
print("(0.1 = 10%, 0.2 = 20%, 0.8 = 80%, 0.9 = 90%)")
print()

# ============================================================
# БЛОК 3: ОПРЕДЕЛЕНИЕ ОПТИМАЛЬНОГО КОЛИЧЕСТВА КЛАСТЕРОВ
# Метод локтя (Elbow)
# ============================================================
print("=== БЛОК 3: ОПРЕДЕЛЕНИЕ ОПТИМАЛЬНОГО k МЕТОДОМ ЛОКТЯ ===")

inertias = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(df)
    inertias.append(km.inertia_)

# Построение графика локтя (обновлённый стиль)
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertias, 'ro-', linewidth=3, markersize=10, markerfacecolor='red', markeredgecolor='darkred')
plt.xlabel('Количество кластеров (k)', fontsize=12, fontweight='bold')
plt.ylabel('Внутрикластерная сумма квадратов (Inertia)', fontsize=12, fontweight='bold')
plt.title('Метод локтя для выбора оптимального k (обновлённая версия)', fontsize=14, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.7, color='gray')
plt.xticks(K_range)
plt.savefig('elbow_plot_individual.png', dpi=150, bbox_inches='tight')
plt.show()

# Определение оптимального k по точке изгиба
# Находим точку максимального изгиба графика
if len(inertias) > 2:
    diffs = np.diff(inertias)
    if len(diffs) > 1:
        diffs2 = np.diff(diffs)
        optimal_k = K_range[np.argmax(diffs2) + 1]
    else:
        optimal_k = 4
else:
    optimal_k = 4

print(f"Оптимальное количество кластеров (по методу локтя): {optimal_k}\n")

# ============================================================
# БЛОК 4: ОБУЧЕНИЕ МОДЕЛИ KMEANS
# ============================================================
print("=== БЛОК 4: ОБУЧЕНИЕ МОДЕЛИ K-MEANS ===")

kmeans = KMeans(n_clusters=optimal_k, init='k-means++',
                n_init=10, random_state=42, max_iter=300)
kmeans.fit(df)

# Извлечение результатов
labels = kmeans.labels_
centroids = kmeans.cluster_centers_
inertia = kmeans.inertia_
n_iter = kmeans.n_iter_

print(f"Модель обучена с k={optimal_k}")
print(f"Количество итераций до сходимости: {n_iter}")
print()

# ============================================================
# БЛОК 5: ВЫВОД РЕЗУЛЬТАТОВ В КОНСОЛЬ
# ============================================================
print("=== БЛОК 5: ВЫВОД РЕЗУЛЬТАТОВ КЛАСТЕРИЗАЦИИ ===")

print("1. Предсказанные кластеры для первых 20 точек данных:")
print(labels[:20])
print()

print("2. Координаты центроидов для каждого кластера:")
for i, cent in enumerate(centroids):
    cent_pct = cent[2]  # параметр 3 в процентах
    print(f"   Кластер {i}: ({cent[0]:.4f}, {cent[1]:.4f}, {cent[2]:.1f} = {cent[2]*100:.0f}%)")
print()

print(f"3. Внутрикластерная сумма квадратов (inertia): {inertia:.4f}")
print(f"4. Количество итераций: {n_iter}")
print()

# Подсчет размера каждого кластера
cluster_sizes = Counter(labels)
print("5. Размер каждого кластера:")
for cluster_id in range(optimal_k):
    print(f"   Кластер {cluster_id}: {cluster_sizes[cluster_id]} точек ({cluster_sizes[cluster_id]/n_samples*100:.1f}%)")
print()

# Распределение по категориям параметра 3
print("6. Распределение значений параметра 3 по кластерам:")
for cluster_id in range(optimal_k):
    cluster_mask = (labels == cluster_id)
    cluster_param3 = df.loc[cluster_mask, 'Параметр_3']
    distribution = Counter(cluster_param3)
    dist_str = {f"{k*100:.0f}%": v for k, v in distribution.items()}
    print(f"   Кластер {cluster_id}: {dist_str}")
print()

# ============================================================
# БЛОК 6: ВИЗУАЛИЗАЦИЯ КЛАСТЕРОВ (ОБНОВЛЁННАЯ)
# 3D-график + матрица 2D-графиков
# ============================================================
print("=== БЛОК 6: ВИЗУАЛИЗАЦИЯ КЛАСТЕРОВ (ОБНОВЛЁННАЯ ВЕРСИЯ) ===")

# 1. 3D-визуализация (изменены: цветовая схема, размер точек, прозрачность, заголовок)
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

# ИЗМЕНЕНИЕ 1: новая цветовая схема plasma вместо viridis
colors = plt.cm.plasma(np.linspace(0, 1, optimal_k))

for cluster_id in range(optimal_k):
    cluster_data = df[labels == cluster_id]
    ax.scatter(cluster_data['Параметр_1'],
               cluster_data['Параметр_2'],
               cluster_data['Параметр_3'],
               c=[colors[cluster_id]],
               label=f'Кластер {cluster_id}',
               s=60,           # ИЗМЕНЕНИЕ 2: увеличен размер точек с 40 до 60
               alpha=0.9,      # ИЗМЕНЕНИЕ 3: увеличена прозрачность с 0.7 до 0.9
               edgecolors='black',
               linewidth=0.5)

ax.scatter(centroids[:, 0],
           centroids[:, 1],
           centroids[:, 2],
           marker='X',
           c='lime',           # ИЗМЕНЕНИЕ 4: центроиды стали зелёными вместо красных
           s=250,              # увеличен размер центроидов
           label='Центроиды',
           edgecolors='darkgreen',
           linewidths=3)

ax.set_xlabel('Параметр 1 [0.1; 5]', fontsize=11, fontweight='bold')
ax.set_ylabel('Параметр 2 [0.1; 3]', fontsize=11, fontweight='bold')
ax.set_zlabel('Параметр 3 (10%,20%,80%,90%)', fontsize=11, fontweight='bold')
# ИЗМЕНЕНИЕ 5: обновлённый заголовок
ax.set_title('Визуализация кластеров (3D) - Вариант 1 (обновлённая версия с цветовой схемой plasma)', fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=10)
plt.savefig('clusters_3d_individual.png', dpi=150, bbox_inches='tight')
plt.show()

# 2. Матрица диаграмм рассеяния (2D) - обновлённая
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

# ИЗМЕНЕНИЕ 6: новая цветовая палитра для 2D графиков
palette = 'plasma'

# График 1: Параметр 1 vs Параметр 2
sns.scatterplot(data=df, x='Параметр_1', y='Параметр_2',
                hue=labels, palette=palette, ax=axes[0], s=60, alpha=0.8)
axes[0].scatter(centroids[:, 0], centroids[:, 1],
                marker='X', c='lime', s=200, label='Центроиды', edgecolors='darkgreen', linewidths=2)
axes[0].set_title('Параметр 1 vs Параметр 2 (обновлённый)', fontsize=12, fontweight='bold')
axes[0].legend(loc='upper right', fontsize=9)

# График 2: Параметр 1 vs Параметр 3
sns.scatterplot(data=df, x='Параметр_1', y='Параметр_3',
                hue=labels, palette=palette, ax=axes[1], s=60, alpha=0.8)
axes[1].scatter(centroids[:, 0], centroids[:, 2],
                marker='X', c='lime', s=200, label='Центроиды', edgecolors='darkgreen', linewidths=2)
axes[1].set_title('Параметр 1 vs Параметр 3 (обновлённый)', fontsize=12, fontweight='bold')
axes[1].legend(loc='upper right', fontsize=9)

# График 3: Параметр 2 vs Параметр 3
sns.scatterplot(data=df, x='Параметр_2', y='Параметр_3',
                hue=labels, palette=palette, ax=axes[2], s=60, alpha=0.8)
axes[2].scatter(centroids[:, 1], centroids[:, 2],
                marker='X', c='lime', s=200, label='Центроиды', edgecolors='darkgreen', linewidths=2)
axes[2].set_title('Параметр 2 vs Параметр 3 (обновлённый)', fontsize=12, fontweight='bold')
axes[2].legend(loc='upper right', fontsize=9)

# График 4: Распределение параметра 3 по кластерам (обновлённый стиль)
sns.histplot(data=df, x='Параметр_3', hue=labels, multiple='stack', ax=axes[3], palette=palette, alpha=0.8)
axes[3].set_title('Распределение параметра 3 по кластерам (обновлённое)', fontsize=12, fontweight='bold')
axes[3].set_xticks([0.1, 0.2, 0.8, 0.9])
axes[3].set_xticklabels(['10%', '20%', '80%', '90%'])
axes[3].set_xlabel('Параметр 3')
axes[3].set_ylabel('Количество')

plt.tight_layout()
plt.savefig('clusters_2d_matrix_individual.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n=== СОХРАНЕННЫЕ ФАЙЛЫ (ОБНОВЛЁННЫЕ) ===")
print("1. elbow_plot_individual.png - график метода локтя (обновлённый стиль)")
print("2. clusters_3d_individual.png - 3D-визуализация кластеров (цветовая схема plasma)")
print("3. clusters_2d_matrix_individual.png - матрица 2D-графиков (обновлённая)")
print("\n=== МИКРОСЕРВИС (ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ, ОБНОВЛЁННАЯ ВЕРСИЯ) ЗАВЕРШИЛ РАБОТУ ===")