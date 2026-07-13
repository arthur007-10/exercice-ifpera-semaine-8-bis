
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Prédiction du fev (hommes)", page_icon="🫁")

DATA_URL = "https://raw.githubusercontent.com/pefura/IFPERA/main/Cameroon_lung_function.csv"

# MODELE_CHOISI est fixe ici a "random_forest" ou "mlp" selon le resultat
# obtenu dans le notebook (comparaison des R2 en validation croisee).
MODELE_CHOISI = "mlp"

@st.cache_resource
def train_model():
    """
    Charge la base, prepare les donnees des sujets masculins et entraine
    le modele retenu (Random Forest ou reseau de neurones) pour predire
    le fev en fonction de l'age et de la taille.
    Mis en cache : l'entrainement ne se fait qu'une seule fois par session serveur.
    """
    df = pd.read_csv(DATA_URL, sep=";")
    dataset = df.loc[df["sex"] == 1, ["age", "height", "fev"]].reset_index(drop=True)

    X = dataset[["age", "height"]]
    y = dataset["fev"]

    if MODELE_CHOISI == "random_forest":
        model = RandomForestRegressor(
            n_estimators=400, max_depth=None, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        )
    else:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(
                hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
                max_iter=3000, early_stopping=True, random_state=42
            ))
        ])

    model.fit(X, y)
    return model


with st.spinner("Chargement des données et entraînement du modèle..."):
    model = train_model()

st.title("🫁 Prédiction du fev (hommes)")
st.markdown(
    "Application de prédiction du **fev** (volume expiratoire maximal à la 1ère seconde) "
    "chez l'homme, à partir de l'**âge** et de la **taille**."
)

st.sidebar.header("Caractéristiques du sujet")
age = st.sidebar.slider("Âge (années)", min_value=4, max_value=95, value=30, step=1)
height = st.sidebar.slider("Taille (cm)", min_value=90, max_value=200, value=170, step=1)

if st.sidebar.button("Prédire"):
    X_new = pd.DataFrame({"age": [age], "height": [height]})
    pred = model.predict(X_new)[0]

    st.subheader("Résultat de la prédiction")
    st.metric("fev prédit", f"{pred:.2f} L")

    st.info(
        f"Pour un homme de {age} ans et {height} cm, le fev prédit est de **{pred:.2f} L**."
    )
else:
    st.write("Renseignez l'âge et la taille dans la barre latérale, puis cliquez sur *Prédire*.")

st.markdown("---")
st.caption("Modèle entraîné sur les données Cameroon_lung_function. Exercice IFPERA - LOMBAT.")
