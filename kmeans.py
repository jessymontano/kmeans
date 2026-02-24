from typing import Any
import pandas as pd
import numpy as np
import random


def kmeans(data: pd.DataFrame, k: int) -> tuple[pd.DataFrame, list[Any]]:
    """
    Aplica el algoritmo K-Means a un conjunto de datos.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame que contiene los datos de un conjunto de datos.
        Cada fila representa una instancia y cada columna un atributo.
    k : int
        Numero de centroides.

    Returns
    -------
    tuple[pd.DataFrame, list[Any]]
        - DataFrame original con una nueva columna llamada ``cluster`` que indica el índice del cluster asignado a cada instancia.
        - Lista de centroides finales, donde cada centroide es una lista con las coordenadas correspondientes a cada característica.
    """

    #crear copia del dataframe
    df = data.copy()

    # lista de centroides
    centroids = []

    # asignar centroides aleatoriamente
    for i in range(k):
        centroid = []

        for column in df.columns:
            # obtener un valor aleatorio dentro del de valores en la columna
            random_centroid = random.uniform(df[column].min(), df[column].max())
            centroid.append(random_centroid)

        centroids.append(centroid)

    # almacenar resultado de asignación de centroides
    last_result = None

    while True:
        # dataframe para almacenar las distancias
        distances = pd.DataFrame(index=df.index, columns=range(k))
        distances = distances.fillna(0)

        # calcular la distancia de cada atributo de cada instancia a cada centroide
        for i, instance in data.iterrows():
            point = instance.values

            for j, centroid in enumerate(centroids):
                # calcular distancia euclidiana
                distance = np.sum((point - centroid) ** 2)
                distances.at[i, j] = distance

        # asignar el centroide más cercano a cada instancia
        assigned_centroid = distances.idxmin(axis=1)
        df['cluster'] = assigned_centroid

        # verificar si la asignación anterior es igual a la nueva
        if last_result is not None:
            if assigned_centroid.equals(last_result):
                break

        # recalcular centroides
        new_centroids = []

        for i in range(k):
            # obtener puntos del cluster i
            cluster_points = df[df['cluster'] == i].drop('cluster', axis=1)

            if len(cluster_points) > 0:
                # asignar nuevo centroide a partir del promedio de los valores de los puntos
                new_centroid = cluster_points.mean().values.tolist()
            else:
                new_centroid = [
                    random.uniform(df[column].min(), df[column].max())
                    for column in df.columns if column != 'cluster'
                ]

            new_centroids.append(new_centroid)

        centroids = new_centroids

        # guardar resultado para la próxima comparación
        last_result = assigned_centroid.copy()

    return df, centroids