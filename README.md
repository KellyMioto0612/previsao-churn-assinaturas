# Previsão de churn em assinaturas B2B

Quais clientes vão parar de pedir nos próximos 90 dias? Este projeto compara modelos de machine learning com uma regra simples e avalia tudo no tempo, como aconteceria em produção.

> **Dados 100% sintéticos.** A empresa é fictícia e a base é gerada por `src/gerar_dados.py`. Nenhum dado ou parâmetro vem de uma empresa real. Os números abaixo mostram que o método funciona, não o resultado esperado em um caso real.

## Resultado

![Cancelamentos encontrados ao contatar 10% da base](reports/recall_top10.png)

| No período de teste | PR AUC | ROC AUC | Precisão no top 10% | Recall no top 10% |
|---|---|---|---|---|
| Sem modelo | 0,062 | 0,500 | 6% | 10% |
| Regra: maior recência | 0,470 | 0,794 | 39% | 63% |
| **Random Forest** | **0,512** | **0,865** | **40%** | **64%** |

- Contatando 10% da base, o modelo encontra 64% dos cancelamentos.
- **A regra simples encontra 63%.** Nesta base, quem só pode contatar 10% dos clientes quase não ganha com o modelo. A vantagem dele aparece ao ordenar a base inteira (ROC AUC de 0,865 contra 0,794).
- A acurácia ficou de fora de propósito: só 6,2% dos casos são churn, então dizer que ninguém cancela já acertaria 93,8%.

## Decisões do projeto

**Alvo.** Churn é não fazer nenhum pedido nos 90 dias seguintes à data base. Só entram clientes que pediram nos 90 dias anteriores, para não "prever" quem já saiu.

**Validação por período.** Cada bloco começa depois que os 90 dias do alvo do bloco anterior terminaram.

| Bloco | Fotos mensais | Uso |
|---|---|---|
| Treino | dez/2023 a dez/2024 | Ajustar os modelos |
| Validação | mar e abr/2025 | Escolher entre regressão logística, Random Forest, LightGBM e XGBoost |
| Teste | jul a set/2025 | Medir o resultado final, uma única vez |

Na validação os modelos ficaram próximos (PR AUC de 0,486 a 0,522), então a escolha do Random Forest não é uma diferença grande.

**Por que não dividir ao acaso.** O mesmo cliente aparece em várias fotos mensais. Na divisão aleatória ele cai no treino e no teste ao mesmo tempo. Com um Random Forest sem ajuste, a PR AUC foi de 0,509 na divisão aleatória e 0,479 por período: o número aleatório é mais otimista.

## O que mais pesa na previsão

![Importância das variáveis por SHAP](reports/shap.png)

As variáveis resumem recência, frequência, valor e tendência dos últimos 12 meses. A recência domina, o que explica por que a regra simples vai tão bem.

## Retenção por coorte

![Retenção por trimestre de entrada](reports/coorte.png)

O 1º trimestre de 2023 reúne todos os clientes que já existiam no início da simulação.

## Como executar

```bash
pip install -r requirements.txt
python src/gerar_dados.py
python src/treinar.py
```

Testes, que incluem a checagem de que as variáveis não usam o futuro: `pip install pytest && pytest`

## Limitações

- A simulação define as causas do churn, então é mais simples que a realidade.
- As fotos de um mesmo cliente não são independentes entre si.
- As notas do modelo não foram calibradas como probabilidade.
- Não há estimativa financeira: ela dependeria de custo de contato e taxa de sucesso reais.
