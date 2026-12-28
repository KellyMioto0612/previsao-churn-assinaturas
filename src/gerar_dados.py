"""Gera uma base sintética de pedidos de uma empresa fictícia de assinatura B2B.

Nenhum valor vem de uma empresa real: todos os parâmetros abaixo foram escolhidos
para a simulação. Cada cliente faz cerca de um pedido por mês e, a cada mês, pode
entrar em declínio (pedidos menores e mais atrasados) ou cancelar.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
INICIO = pd.Timestamp("2023-01-01")
MESES = 36
PLANOS = {"Essencial": 40, "Profissional": 70, "Completo": 110}  # valor por usuário


def gerar(n_clientes=4000, semente=42):
    rng = np.random.default_rng(semente)
    linhas = []
    for cliente in range(1, n_clientes + 1):
        entrada = 0 if rng.random() < 0.55 else int(rng.integers(1, MESES - 3))
        usuarios = max(2, rng.lognormal(3.2, 0.9))
        plano = rng.choice(list(PLANOS), p=[0.5, 0.35, 0.15])
        dia = int(rng.integers(1, 26))
        atraso_habitual = rng.gamma(1.5, 1.5)
        em_declinio = False
        for mes in range(entrada, MESES):
            if not em_declinio and rng.random() < 0.018:
                em_declinio = True
            elif em_declinio and rng.random() < 0.06:
                em_declinio = False  # cliente recuperado
            idade = mes - entrada
            risco = 0.006 + (0.012 if idade < 6 else 0) + (0.004 if usuarios < 10 else 0)
            risco += 0.13 if em_declinio else 0
            if rng.random() < risco:
                break
            if rng.random() < (0.22 if em_declinio else 0.05):
                continue  # mês sem pedido
            usuarios = max(1, usuarios * rng.normal(0.93 if em_declinio else 1.004, 0.04))
            atraso = rng.gamma(1.5, 1.5) + atraso_habitual + (rng.gamma(2, 4) if em_declinio else 0)
            data = INICIO + pd.DateOffset(months=mes) + pd.Timedelta(days=dia - 1 + int(atraso))
            qtd = int(round(usuarios))
            linhas.append((cliente, data, plano, qtd, round(qtd * PLANOS[plano] * rng.normal(1, 0.05), 2)))
    pedidos = pd.DataFrame(linhas, columns=["id_cliente", "dt_pedido", "plano", "qt_usuarios", "vl_pedido"])
    fim = INICIO + pd.DateOffset(months=MESES)
    return pedidos[pedidos["dt_pedido"] < fim].sort_values(["dt_pedido", "id_cliente"]).reset_index(drop=True)


if __name__ == "__main__":
    destino = RAIZ / "data" / "pedidos.csv"
    destino.parent.mkdir(exist_ok=True)
    pedidos = gerar()
    pedidos.to_csv(destino, index=False)
    print(f"{len(pedidos)} pedidos de {pedidos['id_cliente'].nunique()} clientes em {destino}")
