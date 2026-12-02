# Relatório Técnico - Projeto 1: Rede Adaline para Classificação de Retornos de Radares Ionosféricos

**Universidade:** Universidade Federal Rural do Semi-Árido (UFERSA)  
**Disciplina:** PAM0466 – Sistemas Inteligentes  
**Docente:** Prof. Dr. Pedro Thiago Valério de Souza  
**Discente:** Nattan Ferreira Lopes  

---

## 1. Contextualização e Enunciado do Problema

> *"A ionosfera é a camada da atmosfera terrestre que se estende de aproximadamente 60 a 1.000 km de altitude e é fortemente ionizada pela radiação solar. Seu monitoramento contínuo é essencial para aplicações de telecomunicações, navegação por GPS e previsão de tempestades geomagnéticas. Sistemas de radar de alta frequência (HF) são utilizados para sondar essa camada: pulsos de rádio são emitidos em direção à ionosfera e os sinais refletidos são analisados para determinar se a estrutura ionosférica está bem definida ou não.*  
> *O Brasil ocupa uma posição geograficamente privilegiada e ao mesmo tempo desafiadora. O país está situado sobre a anomalia de ionização equatorial, uma região onde a estrutura da ionosfera é altamente irregular e sujeita a perturbações intensas. Neste projeto, você implementará uma Rede Adaline para classificar automaticamente retornos de radar ionosférico, distinguindo sinais que indicam a presença de estrutura eletrônica coerente na ionosfera daqueles que não a indicam.*  
> *O projeto utiliza o dataset Ionosphere, disponível no repositório UCI Machine Learning Repository (https://archive.ics.uci.edu/ml/datasets/Ionosphere). O conjunto foi coletado pelo sistema de radar Goose Bay, no Labrador (Canadá), e contribuído por Vince Sigillito do Laboratório de Física Aplicada da Universidade Johns Hopkins. Ele contém 351 amostras de retornos de radar, cada uma descrita por 34 atributos contínuos correspondentes a valores complexos obtidos pela autocorrelação de pulsos de radar emitidos por antenas separadas em fase. O rótulo binário indica se o retorno é good (estrutura ionosférica detectada, classe $+1$) ou bad (sem estrutura coerente, ou seja, os raios atravessam a ionosfera, classe $-1$). Do total de amostras, 225 são da classe good e 126 da classe bad."*

---

## 2. Resolução das Tarefas Solicitadas

---

### Tarefa 1: Preparação dos Dados, Limpeza e Justificativa Algébrica da Normalização

> **Enunciado:** *"1. Preparação dos dados: carregue o dataset e recodifique o rótulo de classe para valores numéricos bipolares: $+1$ para good e $-1$ para bad. Verifique se há valores ausentes ou atributos constantes que devam ser removidos antes do treinamento. Em seguida, normalize todos os atributos utilizando a padronização $Z$-score. Justifique algebricamente a necessidade da normalização para que o processo da regra Delta seja estável."*

#### 1.1. Preparação, Recodificação e Higienização dos Atributos
1. **Carregamento e Recodificação Bipolar:** As 351 instâncias do dataset *Ionosphere* foram carregadas e o atributo alvo categórico original (`'g'` e `'b'`) foi convertido para a representação numérica bipolar exigida pela arquitetura Adaline:
   - **`'g'` (*good*) $\to +1$**: **225 amostras** (64,10% do conjunto), indicando estrutura eletrônica ionosférica coerente capaz de refletir pulsos HF.
   - **`'b'` (*bad*) $\to -1$**: **126 amostras** (35,90% do conjunto), indicando ausência de retorno estruturado (transparência ionosférica ou interferência/dispersão severa).
2. **Verificação de Valores Ausentes:** A inspeção completa da matriz de dados (`df.isnull().sum().sum()`) constatou **0 valores nulos ou ausentes** nas 351 amostras.
3. **Identificação e Remoção de Atributos Constantes:** Avaliando a cardinalidade de valores distintos e o desvio-padrão das 34 variáveis preditoras, identificou-se que o **2º atributo (`attr_02`) é estritamente constante**, assumindo valor **`0.0` em todas as 351 observações** ($\mu_2 = 0{,}0$ e $\sigma_2 = 0{,}0$).  
   - *Significado físico:* Os 34 atributos correspondem a 17 pares (parte real e parte imaginária) da função de autocorrelação complexa dos pulsos recebidos pelo arranjo de antenas; para atraso nulo (*lag 0*), a parte imaginária da autocorrelação de um sinal estacionário é identicamente nula.  
   - *Necessidade de remoção:* Na padronização $Z$-score, $\sigma_2 = 0$ produziria indeterminação algébrica por divisão por zero ($z_2 = \frac{0 - 0}{0}$), além de não contribuir para o ajuste sináptico ($\Delta w_2 = \eta e^{(k)} \cdot 0 = 0$) e inserir um autovalor nulo na matriz de correlação das entradas. Após o descarte de `attr_02`, restaram **33 atributos contínuos válidos**.
4. **Padronização $Z$-score sem Vazamento de Dados (*Data Leakage*):** Os 33 atributos remanescentes foram padronizados via `StandardScaler` ($z_j = \frac{x_j - \mu_j}{\sigma_j}$), ajustando-se $\mu_j$ e $\sigma_j$ exclusivamente sobre o conjunto de treinamento (`fit_transform`) e aplicando-se a mesma transformação sobre o conjunto de teste (`transform`), resultando em média nula e variância unitária para cada variável de entrada no treino.

#### 1.2. Justificativa Algébrica da Necessidade da Normalização para Estabilidade da Regra Delta

Considere uma rede **Adaline** submetida a $p$ amostras de treinamento $\{\mathbf{x}^{(k)}, y_d^{(k)}\}_{k=1}^{p}$, em que $\mathbf{x}^{(k)} = [-1, x_1^{(k)}, x_2^{(k)}, \dots, x_n^{(k)}]^\top \in \mathbb{R}^{n+1}$ representa o vetor de entrada estendido pelo limiar e $\mathbf{w} = [\theta, w_1, w_2, \dots, w_n]^\top \in \mathbb{R}^{n+1}$ denota o vetor de pesos sinápticos. O potencial de ativação linear é dado por $u^{(k)} = \mathbf{w}^\top \mathbf{x}^{(k)}$, e a **Regra Delta (LMS / Widrow-Hoff)** busca minimizar o Erro Quadrático Médio ($E_{\text{qm}}$):

$$E_{\text{qm}}(\mathbf{w}) = \frac{1}{2p} \sum_{k=1}^{p} \left(y_d^{(k)} - \mathbf{w}^\top \mathbf{x}^{(k)}\right)^2$$

Derivando $E_{\text{qm}}(\mathbf{w})$ em relação ao vetor $\mathbf{w}$, obtém-se o gradiente:

$$\nabla E_{\text{qm}}(\mathbf{w}) = \frac{\partial E_{\text{qm}}(\mathbf{w})}{\partial \mathbf{w}} = -\frac{1}{p} \sum_{k=1}^{p} \left(y_d^{(k)} - u^{(k)}\right)\mathbf{x}^{(k)}$$

Pelo algoritmo do Gradiente Descendente ($\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta \nabla E_{\text{qm}}(\mathbf{w}^{(t)})$), utiliza-se **uma única taxa de aprendizagem escalar $\eta > 0$** para todas as coordenadas de $\mathbf{w}$:
- **Modo *on-line* (amostra a amostra):** $\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} + \eta \, e^{(k)} \mathbf{x}^{(k)}$, sendo $e^{(k)} = y_d^{(k)} - \mathbf{w}^{(t)\top}\mathbf{x}^{(k)}$.
- **Modo *batch* (por época):** $\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} + \frac{\eta}{p} \sum_{k=1}^{p} e^{(k)} \mathbf{x}^{(k)}$.

**1. Condição algébrica de estabilidade no modo *on-line*:**  
Pré-multiplicando ambos os lados da regra *on-line* por $\mathbf{x}^{(k)\top}$ e subtraindo o resultado de $y_d^{(k)}$, relaciona-se o erro *a posteriori* $e_{\text{novo}}^{(k)} = y_d^{(k)} - \mathbf{w}^{(t+1)\top}\mathbf{x}^{(k)}$ ao erro *a priori* $e^{(k)}$ sobre a mesma amostra:

$$e_{\text{novo}}^{(k)} = y_d^{(k)} - \left(\mathbf{w}^{(t)\top}\mathbf{x}^{(k)} + \eta \, e^{(k)} \mathbf{x}^{(k)\top}\mathbf{x}^{(k)}\right) = e^{(k)} \left(1 - \eta \|\mathbf{x}^{(k)}\|^2\right)$$

Para que a atualização reduza efetivamente a magnitude do erro ($|e_{\text{novo}}^{(k)}| < |e^{(k)}|$) e impeça amplificação divergente passo a passo, impõe-se a desigualdade:

$$\left|1 - \eta \|\mathbf{x}^{(k)}\|^2\right| < 1 \iff -1 < 1 - \eta \|\mathbf{x}^{(k)}\|^2 < 1 \iff 0 < \eta < \frac{2}{\|\mathbf{x}^{(k)}\|^2} = \frac{2}{1 + \sum_{j=1}^{n} \left(x_j^{(k)}\right)^2}$$

**2. Condição algébrica de estabilidade matricial (espectro da Hessiana):**  
Analogamente, definindo a matriz de correlação das entradas (Hessiana de $E_{\text{qm}}$) por $\mathbf{R} = \nabla^2 E_{\text{qm}}(\mathbf{w}) = \frac{1}{p}\mathbf{X}^\top\mathbf{X}$ e o erro paramétrico $\mathbf{v}^{(t)} = \mathbf{w}^{(t)} - \mathbf{w}^*$ em torno do minimizador global $\mathbf{w}^*$ (onde $\mathbf{R}\mathbf{w}^* = \frac{1}{p}\mathbf{X}^\top\mathbf{y}_d$), a evolução dos pesos satisfaz:

$$\mathbf{v}^{(t+1)} = \left(\mathbf{I} - \eta \mathbf{R}\right)\mathbf{v}^{(t)} \implies \mathbf{v}^{(t)} = \left(\mathbf{I} - \eta \mathbf{R}\right)^t \mathbf{v}^{(0)}$$

Decompondo $\mathbf{R} = \mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^\top$ em seus autovalores reais positivos $0 < \lambda_{\min} \le \dots \le \lambda_{\max}$, cada modo ortogonal decai segundo $(1 - \eta \lambda_i)^t$. Portanto, $\lim_{t \to \infty} \mathbf{v}^{(t)} = \mathbf{0}$ ocorre **se, e somente se**:

$$|1 - \eta \lambda_i| < 1 \quad \forall i \iff 0 < \eta < \frac{2}{\lambda_{\max}}$$

**3. Consequência de escalas não normalizadas e papel estabilizador do $Z$-score:**  
Quando os atributos possuem ordens de grandeza ou dispersões heterogêneas ($\sigma_{\text{grande}}^2 \gg \sigma_{\text{pequeno}}^2$) ou médias deslocadas ($\mu_j \neq 0$):
- Os atributos de maior amplitude dominam $\|\mathbf{x}^{(k)}\|^2$ e elevam $\lambda_{\max}$, estreitando severamente a faixa estável $(0,\, 2/\lambda_{\max})$. Um valor moderado de $\eta$ ultrapassa $2/\lambda_{\max}$, fazendo $|1 - \eta\lambda_{\max}| > 1$ e provocando **oscilação divergente explosiva** dos pesos.
- A superfície quadrática de $E_{\text{qm}}(\mathbf{w})$ assume geometria de vale elíptico estreito com elevado **número de condicionamento** $\kappa(\mathbf{R}) = \frac{\lambda_{\max}}{\lambda_{\min}} \gg 1$. Caso se escolha $\eta$ minúsculo para garantir estabilidade frente a $\lambda_{\max}$, obtém-se $(1 - \eta\lambda_{\min}) \approx 1$, paralisando a convergência dos pesos relativos aos atributos de pequena escala ($\Delta w_j \propto x_j$).

Com a **padronização $Z$-score** ($z_j^{(k)} = \frac{x_j^{(k)} - \mu_j}{\sigma_j}$), impõe-se $\mu_{z_j} = 0$ e $\sigma_{z_j}^2 = 1$ em todas as $n = 33$ coordenadas. Algebricamente, toda a diagonal principal de $\mathbf{R}$ torna-se igual a $1$ e o acoplamento médio com o *bias* é eliminado. Empiricamente no conjunto de treino do *Ionosphere*, essa transformação reduziu a razão de condicionamento $\kappa(\mathbf{R})$ de **$275{,}82$ para $140{,}51$** (elevando $\lambda_{\min}$ de $0{,}0218$ para $0{,}0635$), regularizando a curvatura da superfície de erro e assegurando convergência estável e equilibrada sob uma única taxa $\eta$.

---

### Tarefa 2: Implementação da Rede Adaline e Estudo da Taxa de Aprendizagem ($\eta$)

> **Enunciado:** *"2. Implemente uma rede Adaline para a classificação. Neste caso, pode-se utilizar implementações já disponíveis nas bibliotecas da sklearn. Separe os dados em 80% treino e 20% teste com divisão estratificada. Realize um estudo sobre valores distintos da taxa de aprendizagem (ex: $10^{-4}, 10^{-3}, 10^{-2}, 5 \times 10^{-2}, 10^{-1}$), mantendo fixos o número máximo de épocas ($N = 200$) e o conjunto de treino. Para cada valor, plote a curva de convergência da função de perda em função das épocas de treinamento. Com base nos gráficos um valor de $\eta$ que proporciona convergência mais suave e que resulte em um valor menor da função de perda."*

#### 2.1. Particionamento Estratificado e Configuração do Modelo (`scikit-learn`)
- **Divisão Estratificada (80% / 20%):** Com `random_state=42` e `stratify=y`, obtiveram-se **280 amostras de treino** (179 `good` / 101 `bad` — 63,93% / 36,07%) e **71 amostras de teste** (46 `good` / 25 `bad` — 64,79% / 35,21%), preservando fielmente a proporção original de classes.
- **Implementação via `SGDClassifier`:** Na biblioteca `scikit-learn`, a rede Adaline corresponde ao classificador linear `SGDClassifier` configurado com função de perda quadrática (`loss='squared_error'`), sem penalidade de regularização espúria (`penalty=None`) e com passo fixo (`learning_rate='constant'`, `eta0=eta`), que minimiza exatamente $\frac{1}{2}(y_d - u)^2$ via regra Delta *on-line*:

```python
adaline = SGDClassifier(
    loss="squared_error",
    penalty=None,
    learning_rate="constant",
    eta0=eta,
    random_state=42,
)
```

Para extrair o histórico exato de $E_{\text{qm}}(\mathbf{w}) = \frac{1}{2p}\sum_{k=1}^{p}(y_d^{(k)} - u^{(k)})^2$ ao término de cada época ($1 \dots 200$), executou-se `partial_fit` iterativamente mantendo rigorosamente a mesma sequência de embaralhamento amostral entre todas as taxas avaliadas.

#### 2.2. Resultados Comparativos das Taxas de Aprendizagem ($N = 200$ Épocas)

| Taxa de Aprendizagem ($\eta$) | $E_{\text{qm}}$ Inicial (Época 1) | Menor $E_{\text{qm}}$ Obtido | $E_{\text{qm}}$ Final (Época 200) | Oscilação Final ($\sigma_{\text{últ. 20}}$) | Regime Dinâmico Observado |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **$10^{-4}$ (`0.0001`)** | 0,4618 | 0,1907 | 0,1907 | 0,00022 | Convergência suave, porém lenta (*subconvergido*) |
| **$10^{-3}$ (`0.001`)** | **0,2960** | **0,1850** | **0,1851** | **0,00032** | **Convergência rápida, suave e menor perda (Ótimo)** |
| **$10^{-2}$ (`0.01`)** | 0,2270 | 0,1944 | 0,2328 | 0,03031 | Oscilação ruidosa em torno do mínimo global |
| **$5 \times 10^{-2}$ (`0.05`)** | 95,1023 | 95,1023 | $3{,}60 \times 10^{23}$ | $7{,}43 \times 10^{22}$ | Divergência numérica explosiva |
| **$10^{-1}$ (`0.1`)** | $3{,}04 \times 10^{23}$ | $3{,}04 \times 10^{23}$ | $1{,}73 \times 10^{24}$ | $6{,}69 \times 10^{23}$ | Divergência numérica explosiva imediata |

#### 2.3. Curvas de Convergência da Função de Perda

![Curvas Individuais de Convergência da Rede Adaline por Taxa de Aprendizagem](figuras/p1_curvas_convergencia_individuais.png)

![Comparativo Unificado das Taxas de Aprendizagem em Escala Logarítmica](figuras/p1_curvas_convergencia_comparativo.png)

#### 2.4. Análise das Curvas e Escolha de $\eta$
1. **Para $\eta = 10^{-4}$:** O passo excessivamente conservador gera uma curva monotônica sem ruído, mas impede que os pesos alcancem o mínimo global dentro do orçamento de $N = 200$ épocas ($E_{\text{qm}}$ ainda em queda lenta em $0{,}1907$).
2. **Para $\eta = 10^{-3}$:** Observa-se queda exponencial limpa nas primeiras 25 épocas seguida de estabilização assintótica suave no fundo da superfície quadrática, alcançando o **menor erro quadrático médio final ($E_{\text{qm}} = 0{,}1851$)** com oscilação residual desprezível ($\sigma = 0{,}00032$).
3. **Para $\eta = 10^{-2}$:** No treinamento *on-line*, passos dessa magnitude provocam *overshooting* estocástico a cada amostra atípica; a curva chacoalha continuamente entre $0{,}194$ e $0{,}280$ ($\sigma = 0{,}03031$, quase 100 vezes maior que em $\eta = 10^{-3}$), encerrando em $0{,}2328$.
4. **Para $\eta = 5 \times 10^{-2}$ e $\eta = 10^{-1}$:** Como no espaço padronizado de 33 atributos há amostras de treino com $\|\mathbf{x}^{(k)}\|^2 \approx 133{,}35$, o teto pontual de contração *on-line* situa-se em $\frac{2}{\|\mathbf{x}^{(k)}\|^2} \approx 0{,}015$. Ambas as taxas violam frontalmente a condição algébrica demonstrada na Tarefa 1, fazendo o custo divergir para mais de $10^{23}$.

**Valor Selecionado:** Escolhe-se **$\eta = 10^{-3}$ (`0.001`)**, por proporcionar simultaneamente a **convergência mais suave até o equilíbrio** e o **menor valor final da função de perda**.

---

### Tarefa 3: Avaliação de Desempenho no Conjunto de Teste

> **Enunciado:** *"3. Após treinar com o melhor $\eta$ identificado na atividade anterior, classifique as amostras de teste. Calcule e apresente a matriz de confusão, a acurácia global e as métricas de precisão, recall e F1-score."*

Aplicando a rede Adaline treinada com $\eta = 10^{-3}$ ($N = 200$ épocas) sobre as **71 amostras independentes do conjunto de teste**, obtiveram-se a matriz de confusão e os indicadores analíticos abaixo:

#### 3.1. Matriz de Confusão no Conjunto de Teste ($\eta = 10^{-3}$)

| Classe Real \ Classe Predita | Previsto: `bad` ($-1$) | Previsto: `good` ($+1$) | Suporte Real |
| :--- | :---: | :---: | :---: |
| **Real: `bad` ($-1$)** | **19** (Verdadeiros Negativos) | **6** (Falsos Positivos p/ $+1$) | **25** |
| **Real: `good` ($+1$)** | **0** (Falsos Negativos p/ $+1$) | **46** (Verdadeiros Positivos) | **46** |
| **Total Predito** | **19** | **52** | **71** |

#### 3.2. Métricas de Classificação no Conjunto de Teste

| Escopo / Classe Avaliada | Suporte | Precisão | Recall (Sensibilidade) | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Classe Positiva: `good` ($+1$)** | 46 | **88,46%** (0,8846) | **100,00%** (1,0000) | **0,9388** |
| **Classe Negativa: `bad` ($-1$)** | 25 | **100,00%** (1,0000) | **76,00%** (0,7600) | **0,8636** |
| **Média Macro (*Macro Avg*)** | 71 | **94,23%** (0,9423) | **88,00%** (0,8800) | **0,9012** |
| **Média Ponderada (*Weighted Avg*)** | 71 | **92,52%** (0,9252) | **91,55%** (0,9155) | **0,9123** |
| **Acurácia Global** | **71** | — | — | **91,55% (65/71 acertos)** |

![Matriz de Confusão e Métricas de Classificação no Conjunto de Teste](figuras/p1_matriz_confusao_metricas.png)

**Interpretação Técnica dos Resultados:**  
O classificador linear obteve sólida capacidade de generalização, alcançando **91,55% de acurácia global** e **F1-score de 0,9388** para a classe `good` ($+1$). Nota-se uma assimetria marcante no padrão de erros: o modelo identificou **100% das amostras `good` (46/46)** sem nenhum alarme falso (`FN = 0`), mas classificou incorretamente **6 das 25 amostras `bad` como `good`** (`Recall` da classe `bad` de **76,00%**).

---

### Tarefa 4: Criticidade Operacional dos Erros de Classificação

> **Enunciado:** *"4. Com base na análise anterior, considerando que a classe bad representa ausência de estrutura ionosférica — o que em sistemas operacionais pode indicar falha de transmissão ou interferência, qual tipo de erro de classificação seria mais crítico em uma aplicação real de monitoramento automático? Justifique."*

#### 4.1. Identificação do Erro Mais Crítico
Em um sistema real de monitoramento ionosférico automatizado, o erro **substancialmente mais crítico** consiste em **classificar uma amostra real da classe `bad` ($-1$, ausência de estrutura ionosférica / falha de transmissão ou interferência) como pertencente à classe `good` ($+1$, estrutura refletora normal)**.
- Na convenção bipolar adotada pelo enunciado (`+1 = good` como classe positiva e `-1 = bad` como classe negativa), trata-se de um **Falso Positivo em relação à classe `good` (`Real: bad` $\to$ `Previsto: good`)**.
- Sob o ponto de vista operacional de **detecção de anomalias/falhas** (em que o evento crítico monitorado é a perturbação `bad`), esse mesmo erro representa uma **omissão de alarme (*falso negativo de falha*)**.

#### 4.2. Justificativa Operacional em Sistemas Críticos
No contexto ionosférico — particularmente severo no Brasil em razão da **Anomalia de Ionização Equatorial (AIE)**, das bolhas de plasma equatoriais e da forte cintilação pós-pôr do sol — o impacto assimétrico entre os dois erros é evidente:

1. **Consequências graves de classificar `bad` como `good` (Falsa Normalidade / Omissão de Falha):**
   - **Enlaces de Telecomunicações HF (aviação, operações marítimas, defesa e áreas remotas):** O sistema automático supõe erroneamente que a camada ionosférica sustentará a reflexão celeste (*skywave*) na frequência em uso, quando na verdade o pulso de rádio está atravessando a ionosfera rumo ao espaço ou sofrendo absorção/espalhamento incoerente. Isso provoca **blecaute silencioso de comunicação**, sem que o controlador acione automaticamente a redução para frequências abaixo da MUF (*Maximum Usable Frequency*) ou o chaveamento para canal de contingência via satélite.
   - **Sistemas de Navegação por Satélite (GPS / GNSS):** A não detecção de irregularidades ionosféricas e cintilações impede a emissão de alertas de integridade (*integrity flags*). Receptores em procedimentos críticos (como aproximação aeronáutica por instrumentos, navegação *offshore* e georreferenciamento de precisão) ficam sujeitos a atrasos grupais severos, perda de sintonia de fase (*cycle slips*) e desvios de posicionamento de dezenas de metros sem aviso ao operador.
   - **Alerta Precoce de Clima Espacial:** Omitir distúrbios associados a tempestades geomagnéticas retarda protocolos de proteção em satélites e redes de transmissão.

2. **Consequências brandas do erro oposto — classificar `good` como `bad` (Alarme Falso):**
   - Sinalizar falha quando a ionosfera está coerente induz apenas uma resposta preventiva conservadora (comutação cautelar de frequência, redundância temporária de rota ou inspeção adicional por operador). Há leve perda momentânea de eficiência espectral, **mas nenhuma falha catastrófica ou perda não assistida de comunicação/navegação**.

#### 4.3. Relação Direta com os Resultados da Tarefa 3 e Mitigação

![Distribuição do Potencial Linear nas Amostras de Teste e Erros Críticos](figuras/p1_potencial_decisao_erros.png)

A análise da matriz de confusão da Tarefa 3 e da distribuição do potencial linear $u$ acima evidencia que **todos os 6 erros cometidos pela Rede Adaline no conjunto de teste pertencem exatamente à categoria crítica (`Real: bad` $\to$ `Previsto: good`)**, reduzindo a sensibilidade à condição de falha (`bad`) para **76,00%**. Esse comportamento decorre:
1. **Do desbalanceamento das classes (225 `good` contra 126 `bad`):** Por minimizar o EQM global não ponderado, o hiperplano ótimo do Adaline desloca-se ligeiramente em favor da classe majoritária `+1`;
2. **Da restrição geométrica linear da Rede Adaline:** Enquanto retornos coerentes (`good`) agrupam-se de forma compacta no espaço das 33 autocorrelações, retornos degradados ou ruidosos (`bad`) distribuem-se em sub-regiões heterogêneas que uma única fronteira hiperplana ($u = 0$) não consegue isolar integralmente.

Em uma implantação operacional real, esse risco crítico poderia ser mitigado deslocando-se o **limiar de decisão da função sinal** para um valor positivo ($u \ge \tau > 0$ para atestar `good`, priorizando o *recall* da classe `bad`), atribuindo pesos de custo assimétricos às classes (`class_weight`) ou substituindo o classificador linear por uma **Rede Perceptron Multicamadas (MLP)** capaz de contornar fronteiras não-lineares.
