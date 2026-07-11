import re
import zipfile
import requests

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.neural_network import MLPClassifier

from sklearn.pipeline import Pipeline

from sklearn.metrics import (

    accuracy_score,

    precision_score,

    recall_score,

    f1_score,

    classification_report,

    ConfusionMatrixDisplay

)

import joblib

np.random.seed(42)

print("Librerías cargadas correctamente.")


def load_uci_sentiment_dataset():

    url = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"

    zip_path = Path("sentiment_labelled_sentences.zip")

    extract_dir = Path("sentiment_labelled_sentences")

    response = requests.get(url)

    zip_path.write_bytes(response.content)

    with zipfile.ZipFile(zip_path,"r") as zip_ref:

        zip_ref.extractall(extract_dir)

    files = [

        extract_dir / "sentiment labelled sentences" / "amazon_cells_labelled.txt",

        extract_dir / "sentiment labelled sentences" / "imdb_labelled.txt",

        extract_dir / "sentiment labelled sentences" / "yelp_labelled.txt"

    ]

    dataframes = []

    for file in files:

        temp = pd.read_csv(

            file,

            sep="\t",

            header=None,

            names=["text","sentiment"]

        )

        temp["source"] = file.stem

        dataframes.append(temp)

    return pd.concat(

        dataframes,

        ignore_index=True

    )

df = load_uci_sentiment_dataset()

print(df.head())


print(df.info())

print(df.shape)

print(df["sentiment"].value_counts())

print(df["source"].value_counts())








df["sentiment"].value_counts().sort_index().plot(

    kind="bar",

    figsize=(6,4)

)

plt.title("Distribución de sentimientos")

plt.xlabel("0 = Negativo | 1 = Positivo")

plt.ylabel("Cantidad")

plt.xticks(rotation=0)

plt.show()





def clean_text(text):

    text = text.lower()

    text = re.sub(

        r"[^a-zA-Z\s]",

        " ",

        text

    )

    text = re.sub(

        r"\s+",

        " ",

        text

    ).strip()

    return text

df["clean_text"] = df["text"].apply(

    clean_text

)

print(

    df[["text","clean_text","sentiment"]].head()

)




X = df["clean_text"]

y = df["sentiment"]

X_train,X_test,y_train,y_test = train_test_split(

    X,

    y,

    test_size=0.30,

    random_state=42,

    stratify=y

)

print(

    "Train:",

    X_train.shape

)

print(

    "Test:",

    X_test.shape

)








tfidf = TfidfVectorizer(

    max_features=3000,

    ngram_range=(1,2),

    stop_words="english"

)

X_train_tfidf = tfidf.fit_transform(

    X_train

)

X_test_tfidf = tfidf.transform(

    X_test

)

print(

    X_train_tfidf.shape

)

print(

    X_test_tfidf.shape

)




feature_names = np.array(

    tfidf.get_feature_names_out()

)

tfidf_means = np.asarray(

    X_train_tfidf.mean(axis=0)

).ravel()

top = tfidf_means.argsort()[-20:][::-1]

important_words = pd.DataFrame({

    "Palabra":feature_names[top],

    "TFIDF":tfidf_means[top]

})

print(important_words)




mlp = MLPClassifier(

    hidden_layer_sizes=(64,32),

    activation="relu",

    solver="adam",

    max_iter=300,

    random_state=42,

    early_stopping=True

)

mlp.fit(

    X_train_tfidf,

    y_train

)

print("Modelo entrenado correctamente.")





y_pred = mlp.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nReporte de Clasificación\n")

print(classification_report(y_test, y_pred))




ConfusionMatrixDisplay.from_predictions(

    y_test,

    y_pred

)

plt.title("Matriz de Confusión")

plt.show()





plt.figure(figsize=(8,5))

plt.plot(mlp.loss_curve_)

plt.title("Curva de Pérdida")

plt.xlabel("Iteración")

plt.ylabel("Loss")

plt.grid(True)

plt.show()




new_reviews = [

    "This product is amazing",

    "I hate this movie",

    "Excellent quality",

    "Worst purchase ever",

    "Very happy with the service"

]

new_reviews = [

    clean_text(review)

    for review in new_reviews

]

new_reviews_vector = tfidf.transform(

    new_reviews

)

predictions = mlp.predict(

    new_reviews_vector

)

print("\n===== NUEVAS PREDICCIONES =====")

for review,label in zip(

    new_reviews,

    predictions

):

    sentiment = "Positivo" if label==1 else "Negativo"

    print(f"{review} --> {sentiment}")







results = pd.DataFrame({

    "Texto":X_test,

    "Real":y_test,

    "Predicción":y_pred

})

errors = results[

    results["Real"] != results["Predicción"]

]

print("\nCantidad de errores:")

print(len(errors))

print(errors.head(15))








mlp2 = MLPClassifier(

    hidden_layer_sizes=(128,64,32),

    activation="relu",

    max_iter=300,

    random_state=42,

    early_stopping=True

)

mlp2.fit(

    X_train_tfidf,

    y_train

)

pred2 = mlp2.predict(

    X_test_tfidf

)

acc2 = accuracy_score(

    y_test,

    pred2

)

print("\n============================")

print("Modelo 1:",accuracy)

print("Modelo 2:",acc2)

if acc2 > accuracy:

    print("La arquitectura 2 obtuvo mejor rendimiento.")

else:

    print("La arquitectura 1 obtuvo mejor rendimiento.")










pipeline = Pipeline([

    (

        "tfidf",

        TfidfVectorizer(

            max_features=3000,

            stop_words="english"

        )

    ),

    (

        "mlp",

        MLPClassifier(

            hidden_layer_sizes=(64,32),

            random_state=42,

            max_iter=300,

            early_stopping=True

        )

    )

])

pipeline.fit(

    X_train,

    y_train

)

pipeline_accuracy = pipeline.score(

    X_test,

    y_test

)

print("\nAccuracy Pipeline:")

print(pipeline_accuracy)




joblib.dump(

    pipeline,

    "sentiment_analysis_mlp.pkl"

)

print("\n================================")

print("Modelo guardado correctamente")

print("Archivo: sentiment_analysis_mlp.pkl")

print("================================")













