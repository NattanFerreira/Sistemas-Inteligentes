# Relatório Técnico - Projeto 3: Rede CNN para Classificação de Imagens de Satélite (EuroSAT)

**Universidade:** Universidade Federal Rural do Semi-Árido (UFERSA)  
**Disciplina:** PAM0466 – Sistemas Inteligentes  
**Docente:** Prof. Dr. Pedro Thiago Valério de Souza  
**Discente:** Nattan Ferreira Lopes  

---

## 1. Contextualização e Enunciado do Problema

> *"O monitoramento do uso e da cobertura do solo por imagens de satélite é uma ferramenta estratégica para o Brasil, país de dimensões continentais que abriga biomas como a Amazônia, o Cerrado e a Caatinga... Diferentemente dos problemas anteriores, aqui cada amostra é uma imagem, isto é, um tensor de pixels organizados espacialmente. As Redes Neurais Convolucionais (CNN) contornam as limitações da MLP por meio de filtros que percorrem a imagem com conectividade local e compartilhamento de pesos.*  
> *Neste projeto, você é convidado a construir e treinar uma CNN utilizando o PyTorch para classificar imagens de satélite utilizando a versão RGB do dataset EuroSAT (Sentinel-2), com 27.000 imagens rotuladas de 64×64 pixels e resolução de 10 m/pixel distribuídas em 10 classes: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River e SeaLake."*

---

## 2. Resolução das Tarefas

---

### Tarefa 1: Organização dos Dados, Análise Exploratória e Pré-Processamento

> **Enunciado:** *"Preparação dos dados: carregue a versão RGB do EuroSAT e apresente a quantidade de imagens por classe, discutindo se o conjunto é balanceado. Exiba uma grade com cinco imagens de cada classe. Separe os dados em 70% treino, 15% validação e 15% teste, de forma estratificada e com semente aleatória fixa. Converta as imagens em tensores com valores no intervalo $[0, 1]$ e normalize cada canal (R, G e B) com $Z$-score, usando a média e o desvio-padrão calculados apenas sobre as imagens de treino. Utilize DataLoaders com mini-batches de tamanho 64, embaralhando apenas o conjunto de treino."*

1. **Organização e Contagem por Classe:** A classe `torchvision.datasets.EuroSAT` organiza os 27.000 recortes JPEG ($64 \times 64$ pixels RGB) em 10 pastas correspondentes às classes:
   - Com **3.000 imagens (11,11% cada):** `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Residential` e `SeaLake`;
   - Com **2.500 imagens (9,26% cada):** `Highway`, `Industrial`, `PermanentCrop` e `River`;
   - Com **2.000 imagens (7,41%):** `Pasture`.
2. **Avaliação de Balanceamento:** O conjunto é **razoavelmente balanceado (apenas um leve desbalanceamento)**, pois a razão entre a maior e a menor classe é de apenas **1,5 para 1** (3.000 vs. 2.000). Não há nenhuma classe rara extrema, mas empregou-se divisão estratificada para preservar a mesma proporção nos três subconjuntos e avaliou-se o F1-score macro para dar peso igual às 10 classes. Na análise exploratória das médias RGB, notou-se também que classes de vegetação e plantio (`AnnualCrop`, `PermanentCrop` e `HerbaceousVegetation`) têm cores médias próximas, dependendo bastante da textura espacial para separação.
3. **Divisão Estratificada e Padronização Z-score:** Os dados foram separados com `random_state=42` em **70% treino (18.900 imagens)**, **15% validação (4.050 imagens)** e **15% teste (4.050 imagens)**. As imagens foram convertidas para tensores em $[0, 1]$, normalizadas canal a canal (R, G e B) usando exclusivamente a média e o desvio padrão do conjunto de treino, e carregadas em `DataLoader`s com `batch_size = 64` (embaralhando apenas o treino).

---

### Tarefa 2: Topologia da CNN

> **Enunciado:** *"Implemente uma rede neural convolucional que receba imagens RGB de 64×64 pixels e possua três camadas convolucionais (32, 64 e 128 filtros 3×3, stride 1, padding que preserve as dimensões espaciais e ReLU), cada uma seguida de max pooling 2×2 com passo 2. Após o último pooling, achate os mapas em um vetor conectado a uma camada densa de 128 neurônios com ReLU, seguida da camada de saída com 10 neurônios sem ativação. Utilize Adam e entropia cruzada."*

Para preservar o tamanho espacial nas convoluções $3 \times 3$ com `stride = 1`, utilizou-se `padding = 1`. A sequência de dimensões da classe `EuroSATCNN` totalizou **1.143.242 parâmetros treináveis**:
- **Bloco 1:** `Conv2d(3, 32, kernel_size=3, stride=1, padding=1)` + `ReLU` + `MaxPool2d(2, 2)` $\to 32 \times 32 \times 32$;
- **Bloco 2:** `Conv2d(32, 64, kernel_size=3, stride=1, padding=1)` + `ReLU` + `MaxPool2d(2, 2)` $\to 64 \times 16 \times 16$;
- **Bloco 3:** `Conv2d(64, 128, kernel_size=3, stride=1, padding=1)` + `ReLU` + `MaxPool2d(2, 2)` $\to 128 \times 8 \times 8$;
- **Classificador:** `Flatten()` ($8.192$) $\to$ `Linear(8192, 128)` + `ReLU` $\to$ `Linear(128, 10)` (sem `Softmax`, pois `nn.CrossEntropyLoss()` já aplica `LogSoftmax` internamente sobre os *logits*), treinada com `optim.Adam(lr=1e-3)`.

---

### Tarefa 3: Treinamento por 30 Épocas e Análise de Sobreajuste

> **Enunciado:** *"Treine a CNN por 30 épocas registrando a cada época a loss e a acurácia nos conjuntos de treino e de validação. Ao final, plote as curvas de loss e de acurácia, com treino e validação na mesma figura. Analise as curvas e verifique se há indícios de sobreajuste (overfitting) e a necessidade de parada antecipada, guardando os pesos da época com menor loss de validação."*

Treinando a rede base por 30 épocas em GPU (`Tesla T4`), observou-se claramente a ocorrência de **sobreajuste (*overfitting*)**:
- Até a **época 10**, as métricas de treino e validação melhoraram em conjunto, alcançando a **menor perda de validação na época 10 (`val_loss = 0,3538` e `val_acc = 89,80%`)**, contra `train_loss = 0,1200` (`train_acc = 95,99%`).
- Da época 11 até a época 30, a perda de treino caiu para quase zero (`0,0297`, com `99,10%` de acurácia no treino), enquanto na validação a perda subiu para **`0,5953`** e a acurácia estacionou em `88,72%` (abrindo uma diferença de **+10,38 pontos percentuais** entre treino e validação).
- Logo, a **parada antecipada** foi indispensável, salvando e restaurando os pesos da **época 10**.

---

### Tarefa 4: Avaliação no Conjunto de Teste e Pares Mais Confundidos

> **Enunciado:** *"Utilizando os pesos selecionados na atividade anterior, avalie o modelo no conjunto de teste. Gere a matriz de confusão (10×10) e calcule a acurácia global e a precisão, o recall e o F1-score de cada classe, além das respectivas médias macro. Identifique os três pares de classes mais confundidos entre si e discuta, com exemplos de imagens classificadas incorretamente, por que a rede os confunde."*

Com os pesos da época 10, o modelo base alcançou **90,20% de acurácia global** e **89,89% de F1-score macro** nas 4.050 imagens de teste (Precisão macro de **90,05%** e Recall macro de **89,86%**). As classes com maior F1 foram `Forest` (0,9734), `SeaLake` (0,9719) e `Residential` (0,9642), enquanto as menores foram `Highway` (0,8270) e `PermanentCrop` (0,8296).

#### Os Três Pares de Classes Mais Confundidos (Sem *Data Augmentation*):

| Posição | Par de Classes | Erros $A \to B$ | Erros $B \to A$ | Total de Confusões Mútuas |
| :---: | :--- | :---: | :---: | :---: |
| **1º** | `HerbaceousVegetation` $\leftrightarrow$ `PermanentCrop` | 38 | 17 | **55 erros** |
| **2º** | `Highway` $\leftrightarrow$ `River` | 17 | 27 | **44 erros** |
| **3º** | `AnnualCrop` $\leftrightarrow$ `PermanentCrop` | 26 | 11 | **37 erros** |

**Motivo das Confusões:**
- **`HerbaceousVegetation` $\leftrightarrow$ `PermanentCrop` e `AnnualCrop` $\leftrightarrow$ `PermanentCrop`:** Na resolução de 10 m/pixel usando apenas bandas visíveis RGB, pomares novos, vinhedos e olivais (`PermanentCrop`) apresentam copas pequenas intercaladas com solo aparente ou vegetação rasteira. Isso gera textura e coloração muito parecidas tanto com campos de vegetação herbácea natural quanto com lavouras temporárias (`AnnualCrop`) em crescimento ou entressafra.
- **`Highway` $\leftrightarrow$ `River`:** Ambas aparecem nos recortes $64 \times 64$ como faixas estreitas e contínuas cortando áreas verdes ou rurais. Quando o rio é mais estreito/retilíneo e tem água barrenta com sedimentos (tom acinzentado/marrom próximo ao asfalto), a rede confunde os dois formatos lineares.

---

### Tarefa 5: Treinamento com *Data Augmentation* e Comparação Final

> **Enunciado:** *"Treine novamente a mesma topologia, com os mesmos hiperparâmetros e o mesmo critério de parada antecipada, aplicando data augmentation apenas ao conjunto de treino, com espelhamentos horizontais e verticais e rotações aleatórias. Plote as novas curvas de loss e de acurácia e avalie o modelo no conjunto de teste com as mesmas métricas da atividade anterior. Em seguida, compare os dois modelos [...] Por que essas transformações são adequadas para imagens de satélite, e por que não devem ser aplicadas aos conjuntos de validação e de teste?"*

Aplicaram-se `RandomHorizontalFlip(p=0.5)`, `RandomVerticalFlip(p=0.5)` e `RandomRotation(degrees=30)` exclusivamente ao conjunto de treino. A comparação direta entre os dois modelos mostra ganhos expressivos em todos os critérios:

| Critério Comparado | Sem *Data Augmentation* | Com *Data Augmentation* | Diferença |
| :--- | :---: | :---: | :--- |
| **Época da Parada Antecipada** | Época 10 / 30 | **Época 29 / 30** | Aprendizado útil mantido até o fim |
| **Menor `Val Loss`** | 0,3538 | **0,2148** | Redução de 39,3% na perda de validação |
| **Distância Treino–Val na Época 30 (Acc)** | +10,38 p.p. | **+3,22 p.p.** | Forte redução do *overfitting* |
| **Distância Treino–Val na Época Ótima (Acc)** | +6,19 p.p. | **+2,09 p.p.** | Curvas caminhando próximas |
| **Acurácia Global no Teste** | 90,20% | **93,85%** | **+3,65 p.p.** |
| **Precisão Macro no Teste** | 90,05% | **93,82%** | **+3,77 p.p.** |
| **Recall Macro no Teste** | 89,86% | **93,78%** | **+3,92 p.p.** |
| **F1-Score Macro no Teste** | 89,89% | **93,71%** | **+3,82 p.p.** |
| **Erros `HerbaceousVeg` $\leftrightarrow$ `PermanentCrop`** | 55 | **30** | **-25 erros (-45,5%)** |
| **Erros `Highway` $\leftrightarrow$ `River`** | 44 | **14** | **-30 erros (-68,2%)** |
| **Erros `AnnualCrop` $\leftrightarrow$ `PermanentCrop`** | 37 | **20** | **-17 erros (-45,9%)** |

**Adequação para Imagens de Satélite e Restrição ao Conjunto de Treino:**
- **Por que são adequadas para imagens de satélite?** Porque imagens de satélite são capturadas **de cima para baixo (visada vertical/nadir)**. Diferentemente de fotos tiradas no nível do solo (em que inverter verticalmente coloca o céu para baixo e descaracteriza a cena), um rio, uma rodovia, uma floresta ou uma plantação vista de cima continua pertencendo exatamente à mesma classe independentemente da direção ou rotação geográfica em que aparece.
- **Por que não aplicar na validação e no teste?** A validação e o teste precisam refletir imagens reais e originais exatamente como vêm do satélite, sem bordas interpoladas pela rotação. Além disso, esses dois conjuntos devem ser determinísticos: sortear transformações aleatórias na validação faria a `val_loss` oscilar por acaso a cada época (prejudicando a parada antecipada) e impediria uma comparação justa entre os dois modelos sobre exatamente as mesmas imagens de teste.
