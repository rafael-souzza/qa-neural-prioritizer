"""
QA Neural Prioritzer - Treinamento da Rede Neural
Script para Google Colab: prevê probabilidade de falha em testes.
"""

# === CÉLULA 1: Upload do dataset ===
from google.colab import files
uploaded = files.upload()
# Selecione o arquivo dataset_testes.csv

# === CÉLULA 2: Importações ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib

print("TensorFlow:", tf.__version__)

# === CÉLULA 3: Carregar dados ===
df = pd.read_csv('dataset_testes.csv')
print("Shape:", df.shape)
df.head()

# === CÉLULA 4: Pré-processamento ===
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

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Treino: {X_train.shape[0]} | Teste: {X_test.shape[0]}")

# === CÉLULA 5: Criar modelo ===
model = keras.Sequential([
    layers.Dense(32, activation='relu', input_shape=(6,)),
    layers.Dropout(0.2),
    layers.Dense(16, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(8, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# === CÉLULA 6: Treinar ===
history = model.fit(X_train, y_train, validation_split=0.2, epochs=50, batch_size=32, verbose=1)

# === CÉLULA 7: Gráficos ===
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history['loss'], label='Treino')
ax1.plot(history.history['val_loss'], label='Validação')
ax1.set_title('Loss')
ax1.set_xlabel('Época')
ax1.legend()

ax2.plot(history.history['accuracy'], label='Treino')
ax2.plot(history.history['val_accuracy'], label='Validação')
ax2.set_title('Acurácia')
ax2.set_xlabel('Época')
ax2.legend()

plt.tight_layout()
plt.savefig('curvas_treinamento.png', dpi=150)
plt.show()

# === CÉLULA 8: Avaliação ===
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

print(classification_report(y_test, y_pred, target_names=['Baixa Prob.', 'Alta Prob.']))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Baixa Prob.', 'Alta Prob.'],
            yticklabels=['Baixa Prob.', 'Alta Prob.'])
plt.title('Matriz de Confusão')
plt.savefig('matriz_confusao.png', dpi=150)
plt.show()

# === CÉLULA 9: Salvar modelo ===
model.save('modelo_qa_neural.keras')
joblib.dump(le_modulo, 'le_modulo.pkl')
joblib.dump(le_complexidade, 'le_complexidade.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Modelo e encoders salvos!")

# === CÉLULA 10: Download ===
files.download('modelo_qa_neural.keras')
files.download('le_modulo.pkl')
files.download('le_complexidade.pkl')
files.download('scaler.pkl')
files.download('curvas_treinamento.png')
files.download('matriz_confusao.png')
print("Arquivos baixados!")