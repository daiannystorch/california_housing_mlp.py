```markdown
# 📄 Conteúdo para o `README.md` do seu GitHub

Copie o conteúdo abaixo e crie um arquivo chamado `README.md` no seu repositório no GitHub para apresentar o seu projeto de forma profissional:

```markdown
# Previsão de Preços de Imóveis na Califórnia com Redes Neurais (MLP)

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54) 
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white) 
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white) 
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white) 
![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black)

Este repositório contém uma implementação robusta de uma rede neural **Multilayer Perceptron (MLP)** desenvolvida em **PyTorch** para resolver um problema clássico de regressão: prever o valor mediano de imóveis utilizando o dataset oficial *California Housing*.

O projeto foca em boas práticas de engenharia de Machine Learning, abordando tópicos críticos como prevenção de vazamento de dados (*data leakage*), regularização de redes, parada antecipada (*early stopping*) e comparação analítica com modelos estatísticos tradicionais (*baselines*).

## 🛠️ Tecnologias, Bibliotecas e Conceitos Utilizados

*   **Linguagem:** Python
*   **Framework de Deep Learning:** PyTorch (`nn.Module`, `DataLoader`, `TensorDataset`)
*   **Processamento e Modelagem Clássica:** Scikit-Learn (para manipulação do Dataset, `StandardScaler` e `LinearRegression` de baseline)
*   **Visualização de Dados:** Matplotlib
*   **Otimização:** Otimizador AdamW com decaimento de peso (*weight decay*)
*   **Regularização:** Camadas de `BatchNorm1d` e `Dropout` para prevenção de overfitting
*   **Monitoramento:** Ajuste dinâmico de taxa de aprendizado com `ReduceLROnPlateau` e Early Stopping customizado

## 📈 Resultados Obtidos (Conjunto de Teste)

Abaixo está o comparativo de performance no conjunto de teste independente (15% dos dados separados e nunca vistos pelo modelo durante o treino ou padronização):

| Modelo | RMSE | MAE | R² (Coeficiente de Determinação) |
| :--- | :---: | :---: | :---: |
| **MLP (PyTorch)** | **0.5574** (≈ US$ 55.735) | **0.3796** (≈ US$ 37.960) | **76.51%** |
| Regressão Linear | 0.7213 (≈ US$ 72.129) | 0.5210 (≈ US$ 52.104) | 60.66% |

### 🔍 Análise
O modelo de Deep Learning (MLP) superou significativamente a Regressão Linear clássica, elevando a variância explicada ($R^2$) de **60.6%** para **76.5%** e reduzindo o erro médio absoluto (MAE) em quase **US$ 14.100** por imóvel.

*Nota: O dataset possui valores limitados superiormente em 5.0 (equivalente a US$ 500.000), criando um efeito de teto que limita as métricas em distritos de luxo extremo, uma característica inerente e conhecida do California Housing.*

## 📂 Estrutura do Repositório

*   `california_housing_mlp.py`: Script unificado contendo o pipeline de carregamento, treinamento, avaliação e geração de gráficos.
*   `modelo_mlp.pt`: Dicionário contendo os pesos treinados e parâmetros de escala salvos para inferência direta.
*   `resultados.png`: Gráfico gerado contendo a curva de aprendizado (loss) e o gráfico de dispersão real vs. previsto.

## 🚀 Como Executar o Projeto

1. Instale as dependências:
```bash
pip install torch scikit-learn pandas matplotlib numpy
```
2. Execute o script de treino:
```bash
python california_housing_mlp.py
```
```
```
