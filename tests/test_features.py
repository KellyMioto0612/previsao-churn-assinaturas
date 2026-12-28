import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import treinar
from features import DIAS_CHURN, colunas_modelo, montar_foto
from gerar_dados import gerar

PEDIDOS = gerar(n_clientes=150, semente=1)
BASE = pd.Timestamp("2025-03-31")


def test_variaveis_nao_usam_o_futuro():
    completa = montar_foto(PEDIDOS, BASE)
    so_passado = montar_foto(PEDIDOS[PEDIDOS["dt_pedido"] <= BASE], BASE)
    X = colunas_modelo(completa)
    pd.testing.assert_frame_equal(completa[X], so_passado[X])


def test_alvo_e_ausencia_de_pedido_em_90_dias():
    foto = montar_foto(PEDIDOS, BASE)
    fim = BASE + pd.Timedelta(days=DIAS_CHURN)
    pediu = set(PEDIDOS.loc[PEDIDOS["dt_pedido"].between(BASE, fim, inclusive="right"), "id_cliente"])
    assert all((linha.id_cliente not in pediu) == bool(linha.churn) for linha in foto.itertuples())


def test_periodos_nao_se_sobrepoem():
    prazo = pd.Timedelta(days=DIAS_CHURN)
    assert treinar.TREINO.max() + prazo <= treinar.VALIDACAO.min()
    assert treinar.VALIDACAO.max() + prazo <= treinar.TESTE.min()


def test_base_e_reproduzivel():
    pd.testing.assert_frame_equal(PEDIDOS, gerar(n_clientes=150, semente=1))
