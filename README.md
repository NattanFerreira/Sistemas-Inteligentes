# Sistemas Inteligentes - Listas de Projetos

**Universidade:** Universidade Federal Rural do Semi-Árido (UFERSA)  
**Disciplina:** Sistemas Inteligentes  
**Docente:** Prof. Dr. Pedro Thiago Valério de Souza  
**Discente:** Nattan Ferreira Lopes  

---

## 1. Visão Geral do Repositório

Este repositório contém a implementação prática e os relatórios analíticos dos projetos da **1ª e 2ª Listas de Projetos** da disciplina de Sistemas Inteligentes.

Cada projeto é composto por:
1. **Notebook interativo (`.ipynb`)**: Código fonte estruturado, documentado e com todas as saídas e visualizações gráficas geradas.
2. **Relatório analítico (`.md`)**: Análise teórica e empírica detalhada de cada tarefa solicitada, incluindo interpretação dos resultados e avaliação formal dos modelos.

---

## 2. Estrutura de Diretórios

```text
├── data/                                           # Datasets locais utilizados na 1ª Unidade
│   ├── CCPP/                                       # Combined Cycle Power Plant (Regressão Linear)
│   ├── heart/                                      # Heart Disease Cleveland (Regressão Logística)
│   └── wine/                                       # Wine Quality Red (k-NN)
├── listas/
│   ├── projetos1u.pdf                              # Enunciado oficial da 1ª Lista de Projetos
│   └── projetos2u.pdf                              # Enunciado oficial da 2ª Lista de Projetos
├── projetos-1u/
│   ├── 01_Regressao_Linear_CCPP.ipynb              # Código do Projeto 1 (1ª Unidade)
│   ├── 01_Relatorio_Regressao_Linear.md            # Relatório do Projeto 1 (1ª Unidade)
│   ├── 02_Regressao_Logistica_Heart.ipynb          # Código do Projeto 2 (1ª Unidade)
│   ├── 02_Relatorio_Regressao_Logistica.md          # Relatório do Projeto 2 (1ª Unidade)
│   ├── 03_kNN_Wine_Quality.ipynb                   # Código do Projeto 3 (1ª Unidade)
│   └── 03_Relatorio_kNN.md                         # Relatório do Projeto 3 (1ª Unidade)
├── projetos-2u/
│   ├── 01_Adaline_Ionosphere.ipynb                 # Código do Projeto 1 (2ª Unidade)
│   ├── 01_Relatorio_Adaline_Ionosphere.md          # Relatório do Projeto 1 (2ª Unidade)
│   ├── 02_MLP_NSL_KDD.ipynb                        # Código do Projeto 2 (2ª Unidade)
│   ├── 02_Relatorio_MLP_NSL_KDD.md                 # Relatório do Projeto 2 (2ª Unidade)
│   ├── 03_CNN_EuroSAT.ipynb                        # Código do Projeto 3 (2ª Unidade)
│   └── 03_Relatorio_CNN_EuroSAT.md                 # Relatório do Projeto 3 (2ª Unidade)
├── .gitignore                                      # Arquivos ignorados pelo controle de versão
├── README.md                                       # Documentação principal
└── requirements.txt                                # Dependências do projeto
```

---

## 3. Instruções de Reprodução e Execução

### 3.1 Execução via Google Colab (Recomendado para a 2ª Unidade)
Os notebooks da pasta `projetos-2u/` fazem o download automático dos respectivos datasets (`Ionosphere`, `NSL-KDD` e `EuroSAT RGB`) no armazenamento temporário da sessão, sem exigir arquivos locais pesados:
1. Acesse o [Google Colab](https://colab.research.google.com/) e faça upload do notebook desejado;
2. Para os Projetos 2 e 3 (PyTorch), selecione o acelerador de hardware **GPU T4** (*Ambiente de execução -> Alterar o tipo de ambiente de execução*);
3. Execute todas as células (*Executar tudo*).

### 3.2 Execução Local

#### Clonar o repositório
```bash
git clone https://github.com/NattanFerreira/Sistemas-Inteligentes.git
cd Sistemas-Inteligentes
```

#### Configurar o ambiente virtual

- **Linux / macOS:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```

- **Windows (Prompt de Comando - CMD):**
  ```cmd
  python -m venv .venv
  .venv\Scripts\activate.bat
  ```

#### Instalar dependências e abrir os notebooks
```bash
pip install --upgrade pip
pip install -r requirements.txt
jupyter notebook
```
Alternativamente, abra o diretório no **VS Code** e selecione o kernel do ambiente virtual `.venv`.

---

## 4. Síntese dos Projetos

### 1ª Lista de Projetos (`projetos-1u/`)

| # | Problema | Modelo | Dataset | Relatório Técnico | Notebook |
|:---:|---|---|---|:---:|:---:|
| **1** | Previsão de Energia em Usina de Ciclo Combinado | Regressão Linear Múltipla | UCI CCPP (9.568 amostras) | [Relatório 1](projetos-1u/01_Relatorio_Regressao_Linear.md) | [Notebook 1](projetos-1u/01_Regressao_Linear_CCPP.ipynb) |
| **2** | Diagnóstico de Doenças Cardíacas | Regressão Logística (`liblinear`) | UCI Heart Disease Cleveland (303 pacientes) | [Relatório 2](projetos-1u/02_Relatorio_Regressao_Logistica.md) | [Notebook 2](projetos-1u/02_Regressao_Logistica_Heart.ipynb) |
| **3** | Classificação de Qualidade de Vinhos | $k$-Nearest Neighbors ($k$-NN) | UCI Wine Quality Red (1.599 amostras) | [Relatório 3](projetos-1u/03_Relatorio_kNN.md) | [Notebook 3](projetos-1u/03_kNN_Wine_Quality.ipynb) |

### 2ª Lista de Projetos (`projetos-2u/`)

| # | Problema | Modelo | Dataset | Relatório Técnico | Notebook |
|:---:|---|---|---|:---:|:---:|
| **1** | Classificação de Retornos de Radares Ionosféricos | Rede Adaline (Regra Delta) | UCI Ionosphere (351 amostras) | [Relatório 1](projetos-2u/01_Relatorio_Adaline_Ionosphere.md) | [Notebook 1](projetos-2u/01_Adaline_Ionosphere.ipynb) |
| **2** | Detecção de Ataques em Redes de Computadores | Rede MLP em PyTorch | NSL-KDD (125.973 treino / 22.544 teste) | [Relatório 2](projetos-2u/02_Relatorio_MLP_NSL_KDD.md) | [Notebook 2](projetos-2u/02_MLP_NSL_KDD.ipynb) |
| **3** | Classificação de Uso e Cobertura do Solo em Satélite | Rede CNN em PyTorch | EuroSAT RGB (27.000 imagens) | [Relatório 3](projetos-2u/03_Relatorio_CNN_EuroSAT.md) | [Notebook 3](projetos-2u/03_CNN_EuroSAT.ipynb) |

---

## 5. Tecnologias e Bibliotecas Utilizadas

- **Linguagem:** Python 3.10+
- **Manipulação de Dados:** `pandas`, `numpy`
- **Visualização de Dados:** `matplotlib`, `seaborn`
- **Modelagem Clássica e Avaliação:** `scikit-learn`
- **Redes Neurais e Visão Computacional:** `torch` (PyTorch), `torchvision`
- **Ambiente Interativo:** `jupyter`, `ipykernel`, Google Colab
