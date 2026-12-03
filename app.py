import pandas as pd
import streamlit as st
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Pipeline Wine", layout="wide")
st.title("🍷 Pipeline de classification : jeu Wine")

# ---------- 1. Exploration ----------
wine = load_wine(as_frame=True)
X, y = wine.data, wine.target
noms = list(wine.target_names)

st.header("1. Exploration des données")
c1, c2, c3 = st.columns(3)
c1.metric("Vins", X.shape[0])
c2.metric("Mesures chimiques", X.shape[1])
c3.metric("Valeurs manquantes", int(X.isna().sum().sum()))

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Répartition des classes")
    st.bar_chart(pd.Series(y).map(dict(enumerate(noms))).value_counts())
with col_b:
    st.subheader("Échelles des variables")
    st.dataframe(X.describe().T[["min", "max", "mean", "std"]].round(2))

# ---------- 2. Découpage ----------
st.header("2. Découpage entraînement / test")
test_size = st.sidebar.slider("Taille du jeu de test", 0.1, 0.4, 0.25, 0.05)
seed = st.sidebar.number_input("random_state", value=42, step=1)

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=test_size, stratify=y, random_state=int(seed)
)
st.write(
    f"Entraînement : **{len(X_tr)}** vins, test : **{len(X_te)}** vins "
    "(découpage **stratifié** pour garder les proportions de classes)."
)

# ---------- 3. Modèles + validation croisée ----------
st.header("3. Comparaison de modèles (validation croisée 5 plis)")



@st.cache_resource
def entrainer(X_tr, y_tr, seed):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    knn = Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier())])
    rf = Pipeline([("m", RandomForestClassifier(random_state=seed))])
    lr = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=1000))])
    g_knn = GridSearchCV(knn, {"m__n_neighbors": list(range(1, 22, 2))},
                         cv=cv, scoring="f1_macro").fit(X_tr, y_tr)
    g_rf = GridSearchCV(rf, {"m__max_depth": [2, 3, 5, 8, None]},
                        cv=cv, scoring="f1_macro").fit(X_tr, y_tr)
    g_lr = GridSearchCV(lr, {"m__C": [0.01, 0.1, 1, 10, 100]},
                        cv=cv, scoring="f1_macro").fit(X_tr, y_tr)
    return g_knn, g_rf, g_lr


g_knn, g_rf, g_lr = entrainer(X_tr, y_tr, int(seed))

res = pd.DataFrame({
    "Modèle": ["k-NN (standardisé)", "Random Forest", "Régression logistique (standardisée)"],
    "Hyperparamètre réglé": ["n_neighbors", "max_depth", "C"],
    "Meilleure valeur": [g_knn.best_params_["m__n_neighbors"],
                         g_rf.best_params_["m__max_depth"],
                         g_lr.best_params_["m__C"]],
    "F1 macro (CV)": [round(g_knn.best_score_, 3), round(g_rf.best_score_, 3),
                      round(g_lr.best_score_, 3)],
})
st.table(res)

k_vals = [p["m__n_neighbors"] for p in g_knn.cv_results_["params"]]
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(k_vals, g_knn.cv_results_["mean_test_score"], marker="o")
ax.set_xlabel("n_neighbors (k)")
ax.set_ylabel("F1 macro (CV)")
ax.set_title("k-NN : réglage de k")
st.pyplot(fig)

# ---------- 4. Évaluation finale ----------
st.header("4. Évaluation finale sur le test")
modeles = {
    "k-NN (standardisé)": g_knn,
    "Random Forest": g_rf,
    "Régression logistique (standardisée)": g_lr,
}
choix = st.radio("Modèle évalué", list(modeles), horizontal=True)
best = modeles[choix].best_estimator_
p = best.predict(X_te)

m1, m2 = st.columns(2)
m1.metric("F1 macro (test)", f"{f1_score(y_te, p, average='macro'):.3f}")
m2.metric("Accuracy (test)", f"{accuracy_score(y_te, p):.3f}")

fig2, ax2 = plt.subplots(figsize=(4, 4))
ConfusionMatrixDisplay(confusion_matrix(y_te, p), display_labels=noms).plot(
    ax=ax2, cmap="Blues", colorbar=False)
st.pyplot(fig2)

# ---------- 5. Justification ----------
st.header("5. Justification des choix")
st.markdown("""
**Prétraitement.** Les 13 variables n'ont pas la même échelle (la *proline* dépasse 1000,
la *hue* est proche de 1). Je standardise (`StandardScaler`) dans un `Pipeline`, ce qui
est indispensable pour k-NN (basé sur les distances) et évite toute fuite de données :
le scaler est ajusté uniquement sur les plis d'entraînement. Il n'y a aucune valeur
manquante, donc pas d'imputation.

**Découpage.** Découpage stratifié (`stratify=y`), car les classes sont légèrement
déséquilibrées et le jeu est petit (178 vins). Le test n'est utilisé qu'une seule fois,
à la fin.

**Modèles.** k-NN (simple, sensible à l'échelle, hyperparamètre *k*), Random Forest (robuste, sans besoin
de standardisation, *max_depth*) et régression logistique (modèle linéaire, rapide et
interprétable, régularisation *C*). Les
hyperparamètres sont réglés par validation croisée stratifiée à 5 plis, sur
l'entraînement uniquement.
Au test, k-NN et Random Forest obtiennent le même F1 macro (0,956) : avec seulement 45 vins
de test, l'écart n'est pas significatif. À performance égale, je retiens le k-NN, plus simple
et plus rapide à entraîner, sans dépendre de beaucoup de paramètres.

**Métrique.** Avec 3 classes, j'utilise le **F1 macro** : il moyenne le F1 de chaque
classe avec le même poids, donc ne favorise pas la classe majoritaire. La matrice de
confusion montre en plus quelles classes sont confondues.
""")