import seaborn as sns
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo

# análisis exploratorio del dataset iris
if __name__ == '__main__':
    # obtener dataset iris
    iris = fetch_ucirepo(id=53)

    df = iris.data.features
    # agregar columna con los nombres de las clases
    df["species"] = iris.data.targets

    # asignar color a cada clase
    colors = {'Iris-setosa': 'red', 'Iris-versicolor': 'green', 'Iris-virginica': 'blue'}

    # graficar matriz de dispersión
    sns.set_theme(style="whitegrid")
    sns.pairplot(hue="species", palette=colors, data=df)
    plt.show()

    # graficar dispersión petal length vs petal width
    plt.figure(figsize=(10, 6))

    for species in df["species"].unique():
        subset = df[df["species"] == species]
        plt.scatter(x=subset["petal length"], y=subset["petal width"], c=colors[species])

    plt.xlabel("petal length")
    plt.ylabel("petal width")
    plt.title("Iris dataset petal length vs petal width")
    plt.show()
