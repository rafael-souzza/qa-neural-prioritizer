"""
QA Neural Prioritzer - Inferência Local (Versão Leve)
Usa scikit-learn em vez de TensorFlow para rodar no seu PC.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder

print("Carregando dados e treinando modelo leve...")

# Carregar dataset
df = pd.read_csv('data/dataset_testes.csv')

# Pré-processar
le_modulo = LabelEncoder()
le_complexidade = LabelEncoder()

df['modulo_encoded'] = le_modulo.fit_transform(df['modulo'])
df['complexidade_encoded'] = le_complexidade.fit_transform(df['complexidade'])

features = ['modulo_encoded', 'complexidade_encoded', 'tempo_execucao', 
            'alteracoes_recentes', 'historico_falhas', 'cobertura_codigo']
X = df[features].values
y = df['falha'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Treinar MLPClassifier (rede neural leve do scikit-learn)
model = MLPClassifier(
    hidden_layer_sizes=(32, 16, 8),
    activation='relu',
    solver='adam',
    max_iter=100,
    random_state=42
)

model.fit(X_scaled, y)
print(f"Modelo treinado! Acurácia: {model.score(X_scaled, y):.1%}\n")

# Salvar modelo leve
joblib.dump(model, 'model/modelo_sklearn.pkl')
joblib.dump(le_modulo, 'model/le_modulo.pkl')
joblib.dump(le_complexidade, 'model/le_complexidade.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
print("Modelo salvo!\n")


def prever_falha(modulo, complexidade, tempo_execucao, alteracoes_recentes, historico_falhas, cobertura_codigo):
    novo_teste = pd.DataFrame([{
        'modulo': modulo,
        'complexidade': complexidade,
        'tempo_execucao': tempo_execucao,
        'alteracoes_recentes': alteracoes_recentes,
        'historico_falhas': historico_falhas,
        'cobertura_codigo': cobertura_codigo
    }])
    
    novo_teste['modulo_encoded'] = le_modulo.transform(novo_teste['modulo'])
    novo_teste['complexidade_encoded'] = le_complexidade.transform(novo_teste['complexidade'])
    
    X_novo = novo_teste[features].values
    X_scaled_novo = scaler.transform(X_novo)
    
    prob = model.predict_proba(X_scaled_novo)[0][1]
    return prob


# ===== TESTES =====
print("=" * 50)
print("SIMULADOR DE PRIORIZAÇÃO DE TESTES")
print("=" * 50)

print("\n📋 Teste 1: Pagamento + Alta complexidade")
prob = prever_falha('pagamento', 'alta', 45.0, 8, 15, 60.0)
print(f"   Probabilidade de falha: {prob:.1%}")
print(f"   Status: {'🔴 PRIORITÁRIO' if prob > 0.5 else '🟢 Normal'}")

print("\n📋 Teste 2: Cadastro simples")
prob = prever_falha('cadastro', 'baixa', 2.0, 1, 2, 95.0)
print(f"   Probabilidade de falha: {prob:.1%}")
print(f"   Status: {'🔴 PRIORITÁRIO' if prob > 0.5 else '🟢 Normal'}")

print("\n📋 Teste 3: API + Média complexidade")
prob = prever_falha('api', 'media', 10.0, 3, 5, 75.0)
print(f"   Probabilidade de falha: {prob:.1%}")
print(f"   Status: {'🔴 PRIORITÁRIO' if prob > 0.5 else '🟢 Normal'}")

print("\n✅ Inferência concluída! Modelo leve funcionando perfeitamente.")