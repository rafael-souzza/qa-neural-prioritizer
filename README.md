# 🧠 QA Neural Prioritzer

Rede Neural para priorização inteligente de testes de software. O modelo analisa características dos testes e prevê a probabilidade de falha, ajudando times de QA a focar no que realmente importa.

## 🎯 Como funciona

A rede neural analisa 6 features de cada teste:

- **Módulo** (login, pagamento, cadastro, etc.)
- **Complexidade** (baixa, média, alta)
- **Tempo de execução**
- **Alterações recentes** no código
- **Histórico de falhas**
- **Cobertura de código**

E retorna uma **probabilidade de falha (0% a 100%)**, classificando o teste como:

- 🔴 **Alta prioridade** (>50%)
- 🟢 **Baixa prioridade** (≤50%)

## 🏗️ Arquitetura da Rede Neural
Input (6) → Dense(32) → Dropout → Dense(16) → Dropout → Dense(8) → Output (1)

text

- Tipo: MLP (Multi-Layer Perceptron)
- Ativação: ReLU / Sigmoid
- Otimizador: Adam
- Biblioteca: scikit-learn (MLPClassifier)

## 📂 Estrutura do Projeto
qa-neural-prioritizer/
├── data/
│ ├── generate_dataset.py # Gera dataset sintético
│ └── dataset_testes.csv # 1000 amostras
├── model/
│ ├── train.py # Treinamento (Google Colab)
│ ├── evaluate.py # Inferência local
│ ├── modelo_sklearn.pkl # Modelo treinado
│ └── *.pkl # Encoders e Scaler
├── demo/
│ └── dashboard.html # Dashboard interativo
└── README.md

text

## 🚀 Como rodar

### 1. Clonar o repositório
```bash
git clone https://github.com/seu-usuario/qa-neural-prioritizer.git
cd qa-neural-prioritizer
2. Criar ambiente virtual
bash
python -m venv venv
venv\Scripts\activate  # Windows
3. Instalar dependências
bash
pip install numpy pandas scikit-learn joblib
4. Gerar dataset
bash
python data/generate_dataset.py
5. Treinar e testar modelo local
bash
python model/evaluate.py
6. Abrir dashboard
Abra o arquivo demo/dashboard.html no navegador.

📊 Dashboard
O dashboard interativo permite simular diferentes cenários e ver a predição da rede neural em tempo real.

https://demo/dashboard-preview.png

🛠️ Tecnologias
Python 3.12

scikit-learn

NumPy / Pandas

HTML5 + CSS3 + Chart.js

Google Colab (treinamento com GPU)

📈 Resultados
Amostras: 1000 testes sintéticos

Features: 6 características por teste

Camadas: 4 (1 entrada + 3 ocultas + saída)

Acurácia: ~93%

👤 Autor
Rafael — Projeto de portfólio em QA e Machine Learning

⭐ Este projeto foi desenvolvido como parte de um ecossistema de agentes de QA, demonstrando a aplicação prática de redes neurais na priorização de testes automatizados.