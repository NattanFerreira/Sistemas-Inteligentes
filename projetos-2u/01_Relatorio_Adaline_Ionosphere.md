# Relatório Técnico - Projeto 1: Rede Adaline (Radares Ionosféricos)

**Universidade:** Universidade Federal Rural do Semi-Árido (UFERSA)  
**Disciplina:** PAM0466 – Sistemas Inteligentes  
**Docente:** Prof. Dr. Pedro Thiago Valério de Souza  
**Discente:** Nattan Ferreira Lopes  

---

## 1. Contextualização e Enunciado do Problema

> *"A ionosfera é a camada da atmosfera terrestre que se estende de aproximadamente 60 a 1.000 km de altitude e é fortemente ionizada pela radiação solar. Seu monitoramento contínuo é essencial para aplicações de telecomunicações, navegação por GPS e previsão de tempestades geomagnéticas. Sistemas de radar de alta frequência (HF) são utilizados para sondar essa camada: pulsos de rádio são emitidos em direção à ionosfera e os sinais refletidos são analisados para determinar se a estrutura ionosférica está bem definida ou não.*  
> *Neste projeto, você implementará uma Rede Adaline para classificar automaticamente retornos de radar ionosférico, distinguindo sinais que indicam a presença de estrutura eletrônica coerente na ionosfera daqueles que não a indicam.*  
> *O projeto utiliza o dataset Ionosphere (UCI Machine Learning Repository), contendo 351 amostras descritas por 34 atributos contínuos correspondentes a valores complexos obtidos pela autocorrelação de pulsos de radar. O rótulo binário indica se o retorno é good (classe +1, 225 amostras) ou bad (classe -1, 126 amostras)."*

---

## 2. Organização dos Dados e Análise Exploratória (AED)

Antes do treinamento da rede, os dados brutos foram organizados e inspecionados conforme abaixo:

1. **Estruturação do Dataset:** O arquivo `ionosphere.data` não possui cabeçalho e traz 351 linhas por 35 colunas. As 34 primeiras colunas representam os pares (parte real e parte imaginária) da autocorrelação de 17 pulsos do radar, sendo nomeadas no DataFrame como `p01_real`, `p01_imag`, ..., `p17_real`, `p17_imag`, seguidas da coluna alvo `label` (`'g'` ou `'b'`).
2. **Integridade dos Dados:** A verificação com `df.isna().sum()` confirmou ausência total de valores faltantes (0 nulos). Observou-se apenas 1 par de linhas idênticas (índices 102 e 248), ambas com todos os atributos zerados e rótulo `'b'`, representando medições distintas sem sinal refletido.
3. **Identificação de Atributo Constante:** Na estatística descritiva, constatou-se que a coluna `p01_imag` (2º atributo) possui valor `0.0` em todas as 351 amostras ($\sigma = 0$). Fisicamente, a autocorrelação no pulso inicial (defasagem zero) mede a energia do sinal e tem parte imaginária sempre nula.
4. **Comportamento das Classes:** A base possui 225 amostras `good` (64,10%) e 126 `bad` (35,90%). Nos gráficos exploratórios, os sinais `good` mantêm amplitudes reais altas e bem correlacionadas nos primeiros pulsos com decaimento suave, enquanto os sinais `bad` oscilam próximos de zero com maior dispersão.

---

## 3. Resolução das Tarefas

---

### Tarefa 1: Preparação dos Dados e Justificativa Algébrica da Normalização

> **Enunciado:** *"Preparação dos dados: carregue o dataset e recodifique o rótulo de classe para valores numéricos bipolares: $+1$ para good e $-1$ para bad. Verifique se há valores ausentes ou atributos constantes que devam ser removidos antes do treinamento. Em seguida, normalize todos os atributos utilizando a padronização $Z$-score. Justifique algebricamente a necessidade da normalização para que o processo da regra Delta seja estável."*

1. **Recodificação e Limpeza:** Os rótulos foram convertidos para formato bipolar (`'g'` $\to +1$ e `'b'` $\to -1$). Como não havia dados ausentes, removeu-se apenas o atributo constante `p01_imag` ($\sigma = 0$), restando **33 atributos ativos**.
2. **Padronização Z-score:** Os dados foram divididos de forma estratificada em treino (80% = 280 amostras) e teste (20% = 71 amostras) com `random_state=42`, ajustando-se o `StandardScaler` apenas sobre o conjunto de treino para evitar vazamento de dados (*data leakage*).

**Justificativa Algébrica da Estabilidade na Regra Delta:**  
A rede Adaline ajusta o vetor de pesos $\mathbf{w}$ minimizando o Erro Quadrático Médio (EQM):

$$E(\mathbf{w}) = \frac{1}{2p} \sum_{k=1}^{p} \left(y_d^{(k)} - \mathbf{w}^T\mathbf{x}^{(k)}\right)^2$$

O gradiente dessa função em forma matricial é $\nabla E(\mathbf{w}) = \mathbf{R}_{xx}\mathbf{w} - \mathbf{p}_{xy}$, em que $\mathbf{R}_{xx} = \frac{1}{p}\mathbf{X}^T\mathbf{X}$ é a matriz de autocorrelação das entradas. Como no mínimo ótimo $\mathbf{w}^*$ vale $\mathbf{R}_{xx}\mathbf{w}^* = \mathbf{p}_{xy}$, definindo o erro dos pesos na iteração $t$ como $\mathbf{v}(t) = \mathbf{w}(t) - \mathbf{w}^*$, o passo do gradiente descendente resulta em:

$$\mathbf{v}(t+1) = (\mathbf{I} - \eta\mathbf{R}_{xx})\mathbf{v}(t)$$

Decompondo $\mathbf{R}_{xx}$ em seus autovalores $\lambda_i \ge 0$, cada componente do erro decai segundo $(1 - \eta\lambda_i)^t$. Para que $\|\mathbf{v}(t)\| \to 0$ sem divergir, exige-se $|1 - \eta\lambda_i| < 1$, o que impõe o limite:

$$0 < \eta < \frac{2}{\lambda_{\max}(\mathbf{R}_{xx})}$$

Na atualização amostra a amostra ($\mathbf{w} \leftarrow \mathbf{w} + \eta(y_d^{(k)} - u^{(k)})\mathbf{x}^{(k)}$), a condição equivalente de contração do erro depende da norma de entrada: $0 < \eta < \frac{2}{\|\mathbf{x}^{(k)}\|^2}$. Sem a padronização Z-score, variáveis com médias deslocadas ou escalas maiores aumentam $\|\mathbf{x}^{(k)}\|^2$ e $\lambda_{\max}$, estreitando a faixa estável de $\eta$, além de elevar a razão $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}$ (que deixa a descida lenta em uma direção e instável em outra). Ao padronizar para média 0 e desvio padrão 1, o número de condicionamento $\kappa(\mathbf{R}_{xx})$ caiu de **397,71 para 140,51**, estabilizando o treinamento.

---

### Tarefa 2: Implementação da Rede Adaline e Estudo da Taxa de Aprendizagem ($\eta$)

> **Enunciado:** *"Implemente uma rede Adaline para a classificação. Neste caso, pode-se utilizar implementações já disponíveis nas bibliotecas da sklearn. Separe os dados em 80% treino e 20% teste com divisão estratificada. Realize um estudo sobre valores distintos da taxa de aprendizagem (ex: $10^{-4}, 10^{-3}, 10^{-2}, 5 \times 10^{-2}, 10^{-1}$), mantendo fixos o número máximo de épocas ($N = 200$) e o conjunto de treino. Para cada valor, plote a curva de convergência da função de perda em função das épocas de treinamento. Com base nos gráficos, escolha um valor de $\eta$ que proporciona convergência mais suave e que resulte em um valor menor da função de perda."*

Utilizou-se o `SGDClassifier(loss='squared_error', learning_rate='constant', penalty=None, random_state=42)` (validado também contra a implementação manual da Adaline vista em aula), avaliando as 5 taxas de aprendizagem ao longo de $N = 200$ épocas:

| Taxa de Aprendizagem ($\eta$) | Comportamento ao Longo das 200 Épocas | EQM Inicial (Época 1) | EQM Final (Época 200) |
| :---: | :--- | :---: | :---: |
| $10^{-4}$ | Convergência suave, porém lenta (não chega ao fundo do vale) | 0,4619 | 0,1907 |
| **$10^{-3}$** | **Convergência suave, estável e menor perda final (Escolhido)** | **0,3012** | **0,1851** |
| $10^{-2}$ | Converge, mas com bastante oscilação em torno do mínimo | 0,2244 | 0,2250 |
| $5 \times 10^{-2}$ | Diverge na época 3 (ultrapassa o limite crítico $\approx 0,015$) | $44,20$ | $\infty$ |
| $10^{-1}$ | Diverge já na 1ª época (explosão numérica dos pesos) | $1,79 \times 10^{21}$ | $\infty$ |

**Escolha de $\eta$:**  
O valor **$\eta = 10^{-3}$ (0,001)** foi selecionado por apresentar queda suave e contínua da perda, sem as oscilações vistas em $10^{-2}$, atingindo o menor EQM final (**0,1851**, praticamente igual ao mínimo analítico de mínimos quadrados de 0,1850).

---

### Tarefa 3: Avaliação de Desempenho no Conjunto de Teste

> **Enunciado:** *"Após treinar com o melhor $\eta$ identificado na atividade anterior, classifique as amostras de teste. Calcule e apresente a matriz de confusão, a acurácia global e as métricas de precisão, recall e F1-score."*

Com o modelo treinado em $\eta = 10^{-3}$, a avaliação sobre as 71 amostras de teste (46 `good` e 25 `bad`) resultou em:

| Métrica de Desempenho | Classe `+1` (*good*) | Classe `-1` (*bad*) | Média Ponderada |
| :--- | :---: | :---: | :---: |
| **Acurácia Global** | **91,55%** (65/71) | **91,55%** (65/71) | **91,55%** |
| **Precisão** | **88,46%** | 100,00% | 92,52% |
| **Recall (Sensibilidade)** | **100,00%** | 76,00% | 91,55% |
| **F1-Score** | **93,88%** | 86,36% | 91,23% |

#### Matriz de Confusão no Teste:

| Classe Real \ Prevista | Previsto: `bad` ($-1$) | Previsto: `good` ($+1$) |
| :--- | :---: | :---: |
| **Real: `bad` ($-1$)** | **19** | **6** |
| **Real: `good` ($+1$)** | **0** | **46** |

---

### Tarefa 4: Análise do Erro Mais Crítico em Monitoramento Automático

> **Enunciado:** *"Com base na análise anterior, considerando que a classe bad representa ausência de estrutura ionosférica — o que em sistemas operacionais pode indicar falha de transmissão ou interferência, qual tipo de erro de classificação seria mais crítico em uma aplicação real de monitoramento automático? Justifique."*

**Erro Mais Crítico e Justificativa:**  
Em uma aplicação real de monitoramento automático, o erro mais crítico é **classificar um retorno `bad` ($-1$) como `good` ($+1$)** (falso positivo para estrutura coerente / omissão de falha).

- Quando a condição real é `bad`, não há reflexão ionosférica adequada (ou há forte interferência/cintilação). Se o modelo informa que o canal está `good`, o sistema de comunicação HF ou de navegação opera assumindo normalidade, causando perda silenciosa de transmissão ou erro de posicionamento sem acionar rotas alternativas ou troca de frequência.
- O erro inverso (`good` classificado como `bad`) gera apenas um falso alarme preventivo, levando a uma verificação ou reajuste conservador de frequência, sem causar falha inesperada de operação.
- Na matriz de confusão obtida na Tarefa 3, todos os **6 erros** do modelo ocorreram justamente classificando amostras `bad` como `good` (devido ao maior número de exemplos `good` no treino e à maior dispersão espacial dos sinais ruidosos `bad`), o que em produção poderia ser reduzido elevando-se levemente o limiar de decisão acima de zero.
