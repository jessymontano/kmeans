from ucimlrepo import fetch_ucirepo
from kmeans import kmeans
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

if __name__ == '__main__':
    # obtener dataset iris
    iris = fetch_ucirepo(id=53)
    df = iris.data.features

    scaler = StandardScaler()
    normalized_df = pd.DataFrame(
        scaler.fit_transform(df),
        columns=df.columns
    )

    # resultado kmeans con k = 3
    kmeans_result, centroids = kmeans(normalized_df, 3)
    print(kmeans_result)
    centroid_df = pd.DataFrame(centroids,
                               columns=['sepal length', 'sepal width', 'petal length', 'petal width'])
    print(centroid_df.round(2))

    # graficar kmeans con solo petal length y petal width
    plt.figure(figsize=(10, 6))
    colors = ['red', 'green', 'blue']

    for i in range(3):
        # subset del cluster i
        cluster = kmeans_result[kmeans_result['cluster'] == i]
        plt.scatter(cluster['petal length'],
                    cluster['petal width'],
                    c=colors[i],
                    label=i)

    # graficar centroides
    plt.scatter(centroid_df['petal length'],
                centroid_df['petal width'],
                c='black',
                marker='x',
                label='centroids')

    plt.xlabel('petal length')
    plt.ylabel('petal width')
    plt.title('kmeans clustering - petal length vs petal width')
    plt.legend()
    plt.show()

