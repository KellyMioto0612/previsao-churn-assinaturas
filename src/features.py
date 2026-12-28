"""Monta a foto mensal dos clientes: variáveis do passado e alvo do futuro."""
import numpy as np
import pandas as pd

JANELA_HISTORICO = pd.DateOffset(months=12)
DIAS_CHURN = 90
PLANOS = {"Essencial": 1, "Profissional": 2, "Completo": 3}


def montar_foto(pedidos, data_base):
    """Uma linha por cliente ativo em `data_base` (pediu nos últimos 90 dias).

    As variáveis usam só pedidos até a data base. O alvo é 1 quando o cliente
    não faz nenhum pedido nos 90 dias seguintes.
    """
    data_base = pd.Timestamp(data_base)
    horizonte = data_base + pd.Timedelta(days=DIAS_CHURN)
    passado = pedidos[pedidos["dt_pedido"] <= data_base]
    hist = passado[passado["dt_pedido"] > data_base - JANELA_HISTORICO].sort_values("dt_pedido")
    futuro = pedidos[(pedidos["dt_pedido"] > data_base) & (pedidos["dt_pedido"] <= horizonte)]

    dias = (data_base - hist["dt_pedido"]).dt.days
    hist = hist.assign(dias=dias, intervalo=hist.groupby("id_cliente")["dt_pedido"].diff().dt.days)
    g = hist.groupby("id_cliente")
    foto = pd.DataFrame({
        "recencia_dias": g["dias"].min(),
        "frequencia_12m": g.size(),
        "valor_medio": g["vl_pedido"].mean(),
        "usuarios_atual": g["qt_usuarios"].last(),
        "intervalo_medio": g["intervalo"].mean(),
        "intervalo_max": g["intervalo"].max(),
        "plano": g["plano"].last().map(PLANOS),
    })
    foto["tempo_casa_dias"] = (data_base - passado.groupby("id_cliente")["dt_pedido"].min()).dt.days
    recente = hist[hist["dias"] < 90].groupby("id_cliente")
    anterior = hist[(hist["dias"] >= 90) & (hist["dias"] < 180)].groupby("id_cliente")
    foto["pedidos_3m"] = recente.size()
    # Tendência: média dos últimos 3 meses em relação aos 3 anteriores
    foto["tendencia_valor"] = recente["vl_pedido"].mean() / anterior["vl_pedido"].mean()
    foto["tendencia_usuarios"] = recente["qt_usuarios"].mean() / anterior["qt_usuarios"].mean()
    foto["atraso_relativo"] = foto["recencia_dias"] / foto["intervalo_medio"]

    foto = foto[foto["recencia_dias"] < DIAS_CHURN].replace([np.inf, -np.inf], np.nan)
    foto["churn"] = (~foto.index.isin(futuro["id_cliente"])).astype(int)
    foto["data_base"] = data_base
    return foto.reset_index()


def montar_base(pedidos, datas):
    return pd.concat([montar_foto(pedidos, d) for d in datas], ignore_index=True)


def colunas_modelo(base):
    return [c for c in base.columns if c not in ("id_cliente", "churn", "data_base")]
