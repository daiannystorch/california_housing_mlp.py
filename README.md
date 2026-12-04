<div align="center">

<!-- Banner Dinâmico com Efeito de Digitação -->
<a href="https://github.com/daiannystorch/california_housing_mlp.py">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=28&pause=1000&color=EE4C2C&center=true&vCenter=true&width=700&lines=%F0%9F%8F%A1+California+Housing+Predictor;%E2%9A%A1+PyTorch+MLP+vs.+Regress%C3%A3o+Linear;%F0%9F%A7%A0+Deep+Learning+no+Mercado+Imobili%C3%A1rio" alt="Typing SVG" />
</a>

<p>
  <strong>Será que uma Rede Neural consegue prever o preço de uma casa na Califórnia melhor do que a estatística clássica?</strong> 🤔
</p>

<!-- Logos das Tecnologias em Destaque -->
<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib" />
</p>

</div>

---

## 🎯 Sobre o Projeto

Neste projeto, colocamos frente a frente um **Multilayer Perceptron (MLP)** construído com **PyTorch** e uma **Regressão Linear tradicional** para prever o valor mediano de imóveis na Califórnia.

O objetivo é mostrar, na prática, como uma rede neural captura relações não-lineares que escapam de modelos lineares simples — tudo isso seguindo boas práticas para evitar vazamento de dados (*data leakage*).

---

## 🛠️ Stack & Ferramentas

| Tecnologia | Papel no Projeto |
| :--- | :--- |
| ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) | Linguagem base do projeto |
| ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) | Construção, treinamento e avaliação da rede neural (MLP) |
| ![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white) | Split de dados, escalonamento (`Scaler`) e modelo baseline |
| ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white) | Carregamento e manipulação do dataset |
| ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square&logo=plotly&logoColor=white) | Visualização das curvas de aprendizado e previsões |

---

## 🧠 Como o Dado Viaja pela Rede

Antes de arriscar qualquer palpite sobre o preço das casas, os dados passam por uma esteira rigorosa — o `Scaler` só enxerga os dados de treino (sem trapaça! 🚫):

```mermaid
flowchart LR
    A[📦 Dados Brutos] --> B[✂️ Split: 70% Treino / 15% Val / 15% Teste]
    B --> C[⚖️ Scaler apenas no Treino]
    C --> D[🧠 MLP: 8 Entradas → Linear 128 → BatchNorm → ReLU → Dropout → Linear 64 → 💸 Preço]
```

---

## 🥊 Placar do Duelo: MLP vs. Regressão Linear

Avaliados em dados de teste inéditos, quem se saiu melhor?

| Modelo | Precisão (R²) | Erro Médio (MAE) | Status |
| :--- | :---: | :---: | :---: |
| **🧠 MLP (PyTorch)** | **76,51%** | **US$ 37.960** | 🏆 **Vencedor** |
| **📈 Regressão Linear** | 60,66% | US$ 52.104 | 🥈 Baseline |

<details>
  <summary>🏄‍♂️ <strong>Curiosidade: por que até a IA tropeça nas mansões de Malibu? (Clique para abrir)</strong></summary>
  <br>
  O dataset <em>California Housing</em> possui um teto artificial: todos os imóveis avaliados acima de <strong>US$ 500.000</strong> são truncados como <code>5.0</code>. Isso cria uma barreira nos dados que naturalmente limita a precisão nas propriedades de altíssimo padrão — mas no restante do mercado, a rede neural manda muito bem!
</details>

---

## 📊 Resultados Visuais

Ao final do treinamento, o script gera automaticamente o arquivo `resultados.png`:

<div align="center">
  <img src="resultados.png" alt="Gráfico de Resultados do Treinamento" width="85%" />
</div>

* **Esquerda:** Queda da curva de erro (*loss*) no treino e na validação ao longo das épocas.
* **Direita:** Dispersão entre os valores reais e previstos — quanto mais próximo da linha vermelha, mais certeiro foi o modelo.

---

## 🚀 Como Rodar na Sua Máquina

<details open>
  <summary><strong>⚡ Passo a passo rápido</strong></summary>

1. **Clone o repositório:**
   ```bash
   git clone [https://github.com/daiannystorch/california_housing_mlp.py.git](https://github.com/daiannystorch/california_housing_mlp.py.git)
   cd california_housing_mlp.py
   ```

2. **Instale as dependências:**
   ```bash
   pip install torch scikit-learn pandas matplotlib numpy
   ```

3. **Execute o treinamento:**
   ```bash
   python california_housing_mlp.py
   ```

</details>

---

<div align="center">

Feito com ☕ e PyTorch por **Daianny Storch**

<a href="https://github.com/daiannystorch">
  <img src="https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" />
</a>
<a href="https://www.linkedin.com/in/daianny-storch/">
  <img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" />
</a>

</div>
