# ==============================================================================
# Seção 1: Importação das Bibliotecas
# ==============================================================================
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# ==============================================================================
# Seção 2: Definição de Parâmetros e Funções
# ==============================================================================

# Parâmetro da janela de tempo (k). Começaremos com 5.
K_WINDOW_SIZE = 10

def create_windows(data, window_size):
    """
    Cria janelas de dados (X) e seus respectivos alvos (y) a partir de uma série temporal.
    Entrada: k dias anteriores. Saída: próximo dia.
    """
    X, y = [], []
    # Itera sobre os dados, garantindo que haja dados suficientes para a janela e o alvo.
    for i in range(len(data) - window_size):
        # A janela de entrada (X) são os 'window_size' dias a partir de 'i'.
        X.append(data[i:(i + window_size)])
        # O alvo (y) é o dia imediatamente após a janela de entrada.
        y.append(data[i + window_size])
    return np.array(X), np.array(y)
# ==============================================================================
# Seção 3: Carregamento e Análise Inicial dos Dados
# ==============================================================================

# Carregar os dados do arquivo de texto.
# 'parse_dates' converte a coluna 'date' para o tipo datetime.
# 'index_col' define a coluna 'date' como o índice do DataFrame.
try:
    df = pd.read_csv('usd_brl_dataset.txt', sep='\t', parse_dates=['date'], index_col='date')
    print("Dados carregados com sucesso. Amostra:")
    print(df.head())
except FileNotFoundError:
    print("ERRO: Arquivo 'usd_brl_dataset.txt' não encontrado. Verifique o nome e o local do arquivo.")
    exit()

# Extrair apenas a série de cotações como um array numpy.
cotacao_series = df['usd_brl'].values.reshape(-1, 1)

# (Q1) Plotar o histórico completo da série temporal.
plt.figure(figsize=(15, 7))
plt.plot(df.index, df['usd_brl'], label='Cotação Diária USD/BRL')
plt.title('(Q1) Histórico Completo da Cotação Dólar (USD/BRL)')
plt.xlabel('Data')
plt.ylabel('Valor (R$)')
plt.grid(True)
plt.legend()
plt.show()

# ==============================================================================
# Seção 4: Preparação dos Dados para o Modelo
# ==============================================================================

# 1. Criar as janelas de entrada (X) e saída (y).
X, y = create_windows(cotacao_series, K_WINDOW_SIZE)

# 2. Dividir os dados em conjuntos de treino e teste (divisão cronológica).
# Usaremos 80% para treino e 20% para teste, como no roteiro.
split_ratio = 0.8
split_index = int(len(X) * split_ratio)

X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# (Q2) Plotar os conjuntos de treino e teste para confirmar a divisão.
# criacao de um array de datas que corresponde perfeitamente ao array 'y'.
y_dates = df.index[K_WINDOW_SIZE:]

# Divisão das datas
train_dates = y_dates[:split_index]
test_dates = y_dates[split_index:]
plt.figure(figsize=(15, 7))
plt.plot(train_dates, y_train, label='Dados de Treino', color='blue')
plt.plot(test_dates, y_test, label='Dados de Teste', color='orange')
plt.title('(Q2) Divisão dos Dados em Treino e Teste')
plt.xlabel('Data')
plt.ylabel('Valor (R$)')
plt.legend()
plt.grid(True)
plt.show()

# 3. Normalizar os dados (Min-Max Scaling).
# (Q7) A normalização é importante para que o modelo convirja mais rápido e de forma estável.
# O scaler é ajustado ('fit') APENAS com os dados de treino para evitar vazamento de dados.
scaler = MinMaxScaler()
y_train_scaled = scaler.fit_transform(y_train)

# Aplicamos a mesma escala aos dados de teste.
y_test_scaled = scaler.transform(y_test)

# A normalização de X é um pouco mais complexa. Uma abordagem segura é normalizá-lo
# da mesma forma que o y.
X_train_scaled = np.array([scaler.transform(x.reshape(-1, 1)).flatten() for x in X_train])
X_test_scaled = np.array([scaler.transform(x.reshape(-1, 1)).flatten() for x in X_test])

# ==============================================================================
# Seção 5: Construção e Compilação do Modelo de Rede Neural
# ==============================================================================

# Modelo Sequencial com camadas densas (MLP).
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(K_WINDOW_SIZE,)), # Camada de entrada.
    tf.keras.layers.Dense(32, activation='relu'),  # Camada oculta com 32 neurônios.
    tf.keras.layers.Dense(16, activation='relu'),  # Camada oculta com 16 neurônios.
    tf.keras.layers.Dense(1) # Camada de saída com 1 neurônio para regressão (ativação linear).
])

# Compilação do modelo.
model.compile(optimizer='adam',
              loss='mse',
              metrics=['mae', tf.keras.metrics.RootMeanSquaredError(name='rmse')])

model.summary()

# ==============================================================================
# Seção 6: Treinamento do Modelo
# ==============================================================================

# Callback para parar o treinamento cedo se a perda de validação não melhorar.
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=20, # Número de épocas a esperar por uma melhora.
    restore_best_weights=True # Garante que o modelo final tenha os melhores pesos encontrados.
)

# Treinamento do modelo.
history = model.fit(
    X_train_scaled,
    y_train_scaled,
    epochs=300, # Número máximo de épocas.
    batch_size=16, # Tamanho do lote.
    validation_split=0.2, # Separa 20% do treino para validação.
    callbacks=[early_stopping],
    verbose=1
)

# ==============================================================================
# Seção 7: Avaliação do Modelo
# ==============================================================================

# (Q5) Plotar as curvas de perda (loss) de treino e validação para checar overfitting.
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Perda no Treino (loss)')
plt.plot(history.history['val_loss'], label='Perda na Validação (val_loss)')
plt.title('(Q5) Curvas de Aprendizado: Perda de Treino vs. Validação')
plt.xlabel('Épocas')
plt.ylabel('Perda (MSE)')
plt.legend()
plt.grid(True)
plt.show()

# Fazer predições no conjunto de teste.
predictions_scaled = model.predict(X_test_scaled)

# As predições estão na escala [0, 1]. Precisamos revertê-las para a escala original (R$).
predictions = scaler.inverse_transform(predictions_scaled)

# (Q4) Apresentar as métricas de erro (MAE, MSE, RMSE) no conjunto de teste.
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)

print("\n--- Métricas de Avaliação no Conjunto de Teste ---")
print(f"Mean Absolute Error (MAE): R$ {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): R$ {rmse:.4f}")
print("--------------------------------------------------\n")


# (Q3) Plotar predições vs. valores reais é uma ótima figura para o relatório.
plt.figure(figsize=(15, 7))
plt.plot(test_dates, y_test, color='blue', label='Valor Real')
plt.plot(test_dates, predictions, color='red', label='Valor Predito', linestyle='--')
plt.title('Comparação entre Valores Reais e Preditos no Conjunto de Teste')
plt.xlabel('Data')
plt.ylabel('Cotação (R$)')
plt.legend()
plt.grid(True)
plt.show()
