import numpy as np
from math import gamma
from sklearn.neighbors import NearestNeighbors


def wishart(windows, r=3, mu=0.2):
    """Метки окон по алгоритму Вишарта из clustering.ipynb. Шум обозначен нулём."""
    wishart_neighbors = NearestNeighbors(n_neighbors=r, metric="euclidean", algorithm="kd_tree") # для каждого окна ищем расстояние до r соседей
    wishart_neighbors.fit(windows)

    wishart_distances, wishart_indices = wishart_neighbors.kneighbors()
    wishart_radius = wishart_distances[:, -1] # расстояние до r-го соседа для каждого окна

    # тут я сразу посчитала плотность
    dimension = windows.shape[1]
    unit_volume = np.pi ** (dimension / 2) / gamma(dimension / 2 + 1)
    wishart_density = r / (len(windows) * unit_volume * wishart_radius ** dimension)

    wishart_order = np.argsort(wishart_radius) # сортируем окна по расстоянию

    wishart_labels = np.full(len(windows), -1, dtype=int)
    cluster_members = {}
    completed_clusters = set()
    next_label = 1

    for index in wishart_order: # берем окна от меньшего радиуса к большему
        neighbor_labels = wishart_labels[wishart_indices[index]]
        nearby_labels = np.unique(neighbor_labels[neighbor_labels >= 0]) # отбрасываем -1

        # Тут вот эта часть is not connected to any clusters: start new cluster
        if len(nearby_labels) == 0: # среди соседей ещё нет обработанных окон
            wishart_labels[index] = next_label
            cluster_members[next_label] = [index]
            next_label += 1
            continue

        nearby_clusters = nearby_labels[nearby_labels > 0]

        # Соседи относятся только к шуму или к завершенным кластерам, из псевдокода это if all clusters are completed
        if all(label in completed_clusters for label in nearby_clusters):
            wishart_labels[index] = 0
            continue

        if len(nearby_labels) > 1:
            significant_clusters = set()

            for label in nearby_clusters: # для каждого кластера из соседей беру плотности окон
                densities = wishart_density[cluster_members[label]]
                if densities.max() - densities.min() >= mu:
                    significant_clusters.add(label)

            # if k(μ) > 1 or c_1 = 0
            if len(significant_clusters) > 1 or nearby_labels[0] == 0:
                wishart_labels[index] = 0

                for label in nearby_clusters:
                    if label in significant_clusters:
                        completed_clusters.add(label)
                    else:
                        wishart_labels[cluster_members.pop(label)] = 0

                continue

        # Берем кластер с наименьшей меткой, переносим в него окна остальных соседних кластеров и добавляем текущее окно
        first_label = nearby_clusters[0]

        for label in nearby_clusters[1:]:
            members = cluster_members.pop(label)
            wishart_labels[members] = first_label
            cluster_members[first_label].extend(members)

        wishart_labels[index] = first_label
        cluster_members[first_label].append(index)

    return wishart_labels
