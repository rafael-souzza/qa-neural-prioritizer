"""
QA Neural Prioritzer - Gerador de Dataset Sintético
Gera dados realistas de testes de software para treinar a rede neural.
Dataset leve: 1000 amostras (roda tranquilo em qualquer PC).
"""

import numpy as np
import pandas as pd

# Semente para reprodutibilidade
np.random.seed(42)

# Número de amostras
n = 1000

# Features (características dos testes)
modulo = np.random.choice(['login', 'pagamento', 'cadastro', 'relatorio', 'api'], n)
complexidade = np.random.choice(['baixa', 'media', 'alta'], n)
tempo_execucao = np.random.uniform(0.1, 60.0, n)  # segundos
alteracoes_recentes = np.random.randint(0, 10, n)  # nº de arquivos alterados
historico_falhas = np.random.randint(0, 20, n)     # falhas anteriores
cobertura_codigo = np.random.uniform(40, 100, n)   # porcentagem

# Target: probabilidade de falha (0 a 1)
prob_falha = (
    (modulo == 'pagamento') * 0.4 +
    (modulo == 'login') * 0.2 +
    (modulo == 'api') * 0.3 +
    (complexidade == 'alta') * 0.3 +
    (complexidade == 'media') * 0.15 +
    (alteracoes_recentes / 10) * 0.25 +
    (historico_falhas / 20) * 0.35 +
    np.random.normal(0, 0.1, n)  # ruído
)

# Normaliza para 0-1 e cria classificação binária
prob_falha = np.clip(prob_falha, 0, 1)
falha = (prob_falha > 0.4).astype(int)

# Cria DataFrame
df = pd.DataFrame({
    'modulo': modulo,
    'complexidade': complexidade,
    'tempo_execucao': tempo_execucao.round(2),
    'alteracoes_recentes': alteracoes_recentes,
    'historico_falhas': historico_falhas,
    'cobertura_codigo': cobertura_codigo.round(1),
    'prob_falha': prob_falha.round(3),
    'falha': falha  # 1 = alta probabilidade de falhar
})

# Salva
df.to_csv('data/dataset_testes.csv', index=False)

print("Dataset criado com sucesso!")
print(f"Total de amostras: {len(df)}")
print(f"Testes com alta probabilidade de falha: {df['falha'].sum()}")
print(f"Distribuição por módulo:")
print(df['modulo'].value_counts())