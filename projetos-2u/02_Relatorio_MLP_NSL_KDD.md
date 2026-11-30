# Relatório Técnico - Projeto 2: Rede MLP para Detecção de Ataques em Redes (NSL-KDD)

**Universidade:** Universidade Federal Rural do Semi-Árido (UFERSA)  
**Disciplina:** PAM0466 – Sistemas Inteligentes  
**Docente:** Prof. Dr. Pedro Thiago Valério de Souza  
**Discente:** Nattan Ferreira Lopes  

---

## 1. Contextualização e Enunciado do Problema

> *"A segurança de redes de computadores é um dos desafios centrais da infraestrutura digital moderna. Ataques como negação de serviço (DoS), varredura de portas (Probe) e acesso remoto não autorizado (R2L) causam prejuízos bilionários anualmente... Sistemas de Detecção de Intrusão (IDS) são a principal linha de defesa ativa contra essas ameaças. As características de um ataque se misturam às do tráfego legítimo em regiões do espaço de atributos que nenhuma linha reta consegue separar adequadamente. Assim sendo, o Perceptron Multicamadas (MLP), com suas camadas ocultas e funções de ativação não-lineares, torna-se uma escolha natural para este problema.*  
> *Neste projeto, você é convidado a construir e treinar uma rede MLP utilizando o PyTorch para classificar conexões de rede como normais (0) ou ataques (1) utilizando o dataset NSL-KDD: KDDTrain+.txt (125.973 amostras) e KDDTest+.txt (22.544 amostras), descritos por 41 atributos (38 numéricos e 3 categóricos: protocol_type, service e flag)."*

---

## 2. Organização dos Dados e Análise Exploratória (AED)

Na etapa inicial, os dois arquivos da base NSL-KDD foram estruturados e analisados:

1. **Organização das Colunas:** Os arquivos `KDDTrain+.txt` e `KDDTest+.txt` não possuem cabeçalho e trazem 43 colunas. Atribuíram-se os nomes oficiais fornecidos no enunciado e descartou-se a última coluna (`difficulty_level`), restando os 41 atributos de entrada e a coluna de saída `attack_type`.
2. **Integridade e Escalas Numéricas:** Não foram encontrados valores ausentes em nenhum dos arquivos (0 nulos). Entre os 38 atributos numéricos, observaram-se escalas muito distantes: taxas como `serror_rate` variam de 0 a 1, enquanto `src_bytes` e `dst_bytes` chegam à casa de $1{,}38 \times 10^9$ bytes (além de `num_outbound_cmds` possuir apenas zeros).
3. **Diferença de Categorias e Ataques Novos no Teste:** Na análise das colunas categóricas, verificou-se que `protocol_type` (3 valores) e `flag` (11 valores) coincidem nos dois arquivos, mas `service` possui **70 categorias no treino e apenas 64 no teste**. Além disso, enquanto o `KDDTrain+` tem 46,54% de ataques distribuídos em 22 subtipos, o `KDDTest+` tem 56,92% de ataques distribuídos em 37 subtipos — incluindo **17 tipos de ataques inéditos (*zero-day*, somando 3.750 conexões)** que não aparecem no treinamento.

---

## 3. Resolução das Tarefas

---

### Tarefa 1: Preparação e Pré-Processamento dos Dados

> **Enunciado:** *"Preparação dos dados: carregue os arquivos KDDTrain+.txt e KDDTest+.txt com o pandas, atribuindo nomes às colunas [...] As duas últimas colunas refere-se à saída (tipo de ataque e nível de dificuldade, mas essa última deve ser descartada). Aplique one-hot encoding nos três atributos categóricos (protocol_type, service, flag). Em seguida, binarize o rótulo (normal $\to 0$; qualquer ataque $\to 1$) e normalize todos os atributos numéricos com $Z$-score usando apenas as estatísticas do conjunto de treino."*

1. **Binarização e Reserva da Validação:** O rótulo foi convertido para `0` (`normal`) e `1` (qualquer ataque). Atendendo também ao requisito da Tarefa 3, reservaram-se os **20% finais do treino para validação sem embaralhamento** (`100.778` amostras no treino efetivo e `25.195` na validação, mantendo proporção de ataques quase idêntica: 46,52% e 46,62%).
2. **One-Hot Encoding e Padronização Z-score:** Para evitar desalinhamento de colunas por conta das 6 categorias de `service` ausentes no teste, aplicou-se `OneHotEncoder(sparse_output=False, handle_unknown='ignore')` ajustado apenas no conjunto de treino (gerando 84 colunas binárias: $3 + 70 + 11$). Os 38 atributos numéricos foram padronizados via `StandardScaler` usando somente a média e o desvio padrão do treino, resultando em matrizes finais com **122 atributos de entrada**.

---

### Tarefa 2: Implementação da MLP em PyTorch

> **Enunciado:** *"Implementação da MLP em PyTorch: crie uma classe MLP herdando de nn.Module. A função de perda deve ser BCEWithLogitsLoss. Implemente o método forward e instancie o modelo, o otimizador Adam e a função de perda. Encapsule os dados em TensorDataset e utilize um DataLoader com mini-batches de tamanho 256."*

- Criou-se a classe `MLP(nn.Module)` composta por camadas ocultas lineares (`nn.Linear`) seguidas de funções de ativação não-lineares e uma camada final `nn.Linear(in_features, 1)` **sem função de ativação**, entregando o *logit* puro para a função `nn.BCEWithLogitsLoss()` (que aplica a sigmoide junto ao cálculo da entropia cruzada binária de forma estável).
- Os conjuntos foram convertidos em tensores `float32`, encapsulados em `TensorDataset` e carregados em `DataLoader` com `batch_size = 256` (`shuffle=True` no treino e `shuffle=False` na validação e no teste), utilizando o otimizador `optim.Adam(lr=1e-3)`.

---

### Tarefa 3: Treinamento por 50 Épocas, Escolha Topológica e Parada Antecipada

> **Enunciado:** *"Treinamento e monitoramento: treine a MLP por 50 épocas registrando a loss de treino a cada época. Reserve 20% do conjunto de treino como validação (sem embaralhamento após a divisão) e registre também a loss de validação. Ao final, plote as duas curvas na mesma figura. A escolha topológica da rede é de sua responsabilidade. Para isso, recomenda-se testar várias topologias de rede, verificando-se o desempenho no conjunto de validação. Verifique a necessidade de parada antecipada durante o processo de treinamento."*

Foram treinadas e comparadas quatro topologias distintas durante 50 épocas sobre o conjunto de validação:

| Topologia Testada | Ativação | Dropout | Parâmetros | Época de Menor Val Loss | Menor `Val Loss` | `Val Loss` (Época 50) | Acurácia na Validação |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Topologia 3: `[128, 64]`** | **ReLU** | 0,0 | 24.065 | **Época 38** | **0,00900** | 0,01309 | **99,68%** |
| Topologia 2: `[128, 64]` | Tanh | 0,0 | 24.065 | Época 38 | 0,00952 | 0,01057 | 99,72% |
| Topologia 1: `[64]` | ReLU | 0,0 | 7.937 | Época 48 | 0,01166 | 0,01205 | 99,69% |
| Topologia 4: `[128, 64, 32]` | ReLU | 0,2 | 26.113 | Época 48 | 0,01183 | 0,01199 | 99,69% |

**Escolha da Topologia e Análise de Parada Antecipada:**
- A **Topologia 3 (`[128, 64]` com ReLU)** atingiu a menor perda de validação (**0,00900** na época 38) e foi selecionada como arquitetura final.
- As curvas de perda mostraram claramente a necessidade de **parada antecipada (*early stopping*)**: após a época 38, enquanto a `train_loss` seguiu caindo continuamente, a `val_loss` da rede `[128, 64] ReLU` subiu de **0,00900 para 0,01309** na época 50, evidenciando início de *overfitting*. Por isso, restauraram-se os pesos salvos na época 38.

---

### Tarefa 4: Avaliação Final no Conjunto de Teste e Análise de Limiar em IDS

> **Enunciado:** *"Avaliação final: utilizando a arquitetura de melhor desempenho na validação, avalie o modelo no conjunto de teste KDDTest+.txt. Aplique um limiar de 0,5 sobre a saída da sigmoide para obter os rótulos preditos e gere a matriz de confusão. Calcule e reporte acurácia, precisão, recall e F1-score. Em um sistema de detecção de intrusão em produção, qual tipo de erro é mais crítico: um falso negativo (ataque classificado como normal) ou um falso positivo (conexão normal classificada como ataque)? Como essa escolha afeta a definição do limiar de decisão?"*

Aplicando a função sigmoide com limiar padrão **0,5** sobre as 22.544 conexões de `KDDTest+.txt`, obtiveram-se os seguintes resultados:

| Métrica no Teste (`KDDTest+`) | Valor Obtido | Observação Prática |
| :--- | :---: | :--- |
| **Acurácia Global** | **79,05%** | 17.820 conexões classificadas corretamente em 22.544. |
| **Precisão (Ataque)** | **93,12%** | Baixa taxa de alarmes falsos sobre o tráfego legítimo. |
| **Recall (Sensibilidade)** | **68,23%** | 77,60% nos ataques conhecidos do treino vs. 45,55% nos 17 ataques *zero-day* inéditos. |
| **F1-Score (Ataque)** | **78,76%** | Equilíbrio entre precisão e capacidade de detecção no teste. |

#### Matriz de Confusão em `KDDTest+.txt` (Limiar = 0,5):

| Classe Real \ Prevista | Previsto: Normal (0) | Previsto: Ataque (1) |
| :--- | :---: | :---: |
| **Real: Normal (0)** | **9.064** (Verdadeiro Negativo) | **647** (Falso Positivo) |
| **Real: Ataque (1)** | **4.077** (Falso Negativo) | **8.756** (Verdadeiro Positivo) |

**Erro Mais Crítico em Produção e Efeito no Limiar de Decisão:**
- **Qual erro é mais crítico?** Em um IDS em produção, o **Falso Negativo (ataque classificado como conexão normal)** é o mais crítico. Embora um Falso Positivo gere trabalho extra de triagem ou bloqueio preventivo temporário de um acesso legítimo, um único Falso Negativo permite que um ataque passe sem bloqueio nem alerta, podendo causar invasão de máquinas, escalação de privilégio, vazamento de dados ou queda de serviços.
- **Como isso afeta o limiar de decisão?** Como o custo do Falso Negativo é muito maior que o do Falso Positivo, **deve-se diminuir o limiar de decisão abaixo de 0,5** (por exemplo, para a faixa de `0,15` a `0,25`), tornando o classificador mais sensível a comportamentos suspeitos. No experimento complementar realizado no notebook, reduzir o limiar de `0,50` para `0,15` diminuiu 337 Falsos Negativos (de 4.077 para 3.740), elevando o Recall para **70,86%** e o F1-Score para **80,34%**.
