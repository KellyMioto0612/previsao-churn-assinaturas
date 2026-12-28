"""Treina, compara e explica os modelos. Gera métricas e gráficos em reports/."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import colunas_modelo, montar_base

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "reports"
FATIA = 0.10  # equipe consegue contatar 10% da base por mês
AZUL, CINZA = "#1f5fa8", "#b8bec6"

# Cada bloco começa depois que os 90 dias do alvo do bloco anterior terminaram
TREINO = pd.date_range("2023-12-31", "2024-12-31", freq="ME")
VALIDACAO = pd.date_range("2025-03-31", "2025-04-30", freq="ME")
TESTE = pd.date_range("2025-07-31", "2025-09-30", freq="ME")


def criar_modelos():
    return {
        "Regressão logística": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(300, min_samples_leaf=20, n_jobs=-1, random_state=42)),
        "LightGBM": LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=50, random_state=42, verbose=-1),
        "XGBoost": XGBClassifier(n_estimators=200, learning_rate=0.03, max_depth=4, min_child_weight=10, random_state=42),
    }


def avaliar(y, nota):
    y, nota = np.asarray(y), np.asarray(nota)
    n = int(len(y) * FATIA)
    topo = np.argsort(-nota, kind="stable")[:n]
    return {"pr_auc": average_precision_score(y, nota), "roc_auc": roc_auc_score(y, nota),
            "precisao_top10": y[topo].mean(), "recall_top10": y[topo].sum() / y.sum()}


def grafico_coorte(pedidos):
    mes = pedidos["dt_pedido"].dt.to_period("Q")
    entrada = mes.groupby(pedidos["id_cliente"]).transform("min")
    idade = (mes - entrada).apply(lambda x: x.n)
    ativos = pedidos.groupby([entrada.rename("coorte"), idade.rename("trimestre")])["id_cliente"].nunique().unstack()
    retencao = ativos.div(ativos[0], axis=0) * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.imshow(retencao, cmap="Blues", vmin=30, vmax=110, aspect="auto")
    for i, j in np.ndindex(retencao.shape):
        v = retencao.iat[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9, color="white" if v > 80 else "#1a1a1a")
    ax.set_xticks(range(retencao.shape[1]), retencao.columns)
    ax.set_yticks(range(len(retencao)), [f"{p.quarter}º tri {p.year}" for p in retencao.index])
    ax.set_xlabel("Trimestres desde o primeiro pedido")
    ax.set_title("Clientes que seguem pedindo, por trimestre de entrada (%)", loc="left")
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(SAIDA / "coorte.png", dpi=130)
    plt.close(fig)


def grafico_barras(valores, titulo, destaque, arquivo, formato):
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(valores) + 1.2))
    barras = ax.barh(list(valores)[::-1], list(valores.values())[::-1],
                     color=[AZUL if k == destaque or destaque is None else CINZA for k in list(valores)[::-1]])
    ax.bar_label(barras, fmt=formato, padding=4)
    ax.set_title(titulo, loc="left")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_xticks([])
    ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(SAIDA / arquivo, dpi=130)
    plt.close(fig)


def main():
    SAIDA.mkdir(exist_ok=True)
    pedidos = pd.read_csv(RAIZ / "data" / "pedidos.csv", parse_dates=["dt_pedido"])
    treino, valid, teste = (montar_base(pedidos, d) for d in (TREINO, VALIDACAO, TESTE))
    X = colunas_modelo(treino)

    # 1. Escolha do modelo na validação
    validacao = {}
    for nome, modelo in criar_modelos().items():
        modelo.fit(treino[X], treino["churn"])
        validacao[nome] = avaliar(valid["churn"], modelo.predict_proba(valid[X])[:, 1])
    melhor = max(validacao, key=lambda n: validacao[n]["pr_auc"])

    # 2. Resultado final no teste, usado uma única vez
    final = criar_modelos()[melhor]
    completo = pd.concat([treino, valid])
    final.fit(completo[X], completo["churn"])
    resultado = {"Sem modelo (aleatório)": {"pr_auc": teste["churn"].mean(), "roc_auc": 0.5,
                                          "precisao_top10": teste["churn"].mean(), "recall_top10": FATIA},
                 "Regra: maior recência": avaliar(teste["churn"], teste["recencia_dias"]),
                 melhor: avaliar(teste["churn"], final.predict_proba(teste[X])[:, 1])}

    # 3. Demonstração: divisão aleatória, com o mesmo cliente nos dois lados
    tudo = pd.concat([treino, valid, teste])
    modelo_folgado = RandomForestClassifier(300, n_jobs=-1, random_state=42)
    a, b = train_test_split(tudo, test_size=0.3, stratify=tudo["churn"], random_state=42)
    mediana = a[X].median()
    aleatoria = avaliar(b["churn"], modelo_folgado.fit(a[X].fillna(mediana), a["churn"]).predict_proba(b[X].fillna(mediana))[:, 1])
    mediana = completo[X].median()
    temporal = avaliar(teste["churn"], modelo_folgado.fit(completo[X].fillna(mediana), completo["churn"]).predict_proba(teste[X].fillna(mediana))[:, 1])

    metricas = {"modelo_escolhido": melhor, "linhas": {"treino": len(treino), "validacao": len(valid), "teste": len(teste)},
                "taxa_churn": {"treino": treino["churn"].mean(), "validacao": valid["churn"].mean(), "teste": teste["churn"].mean()},
                "acuracia_de_quem_diz_que_ninguem_cancela": 1 - teste["churn"].mean(),
                "validacao": validacao, "teste": resultado,
                "divisao_random_forest_sem_ajuste": {"aleatoria": aleatoria, "por_periodo": temporal}}
    arredondado = json.loads(json.dumps(metricas, default=float), parse_float=lambda v: round(float(v), 3))
    (SAIDA / "metricas.json").write_text(json.dumps(arredondado, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(arredondado, indent=2, ensure_ascii=False))

    grafico_coorte(pedidos)
    grafico_barras({k: v["recall_top10"] * 100 for k, v in resultado.items()},
                   "Cancelamentos encontrados ao contatar 10% da base (%)", melhor, "recall_top10.png", "%.0f%%")
    amostra = teste[X].sample(min(1500, len(teste)), random_state=42)
    if hasattr(final, "steps"):
        prep, est = final[:-1], final[-1]
        amostra = pd.DataFrame(prep.transform(amostra), columns=X)
        explicador = shap.LinearExplainer(est, amostra) if isinstance(est, LogisticRegression) else shap.TreeExplainer(est)
    else:
        explicador = shap.TreeExplainer(final)
    valores = np.asarray(explicador(amostra).values)
    if valores.ndim == 3:
        valores = valores[:, :, 1]
    importancia = pd.Series(np.abs(valores).mean(axis=0), index=X).sort_values(ascending=False).head(8)
    grafico_barras(importancia.to_dict(), "O que mais pesa na previsão (média do |SHAP|)", None, "shap.png", "%.3f")


if __name__ == "__main__":
    main()
