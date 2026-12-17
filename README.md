# Detecção e Medição de Toras de Madeira (`timber_detection`)

Projeto em Python para **detecção, contagem e estimativa de diâmetro (em pixels)** de toras de madeira em imagens de pilhas, utilizando um modelo **YOLO** (`ultralytics`) com pesos pré-treinados em `weights/best.pt`.

Ao final da execução, o pipeline gera:
- **Imagens anotadas** com as caixas delimitadoras, confiança e contagem total de toras (`data/results/imagens_rotuladas/`).
- **Planilha de métricas por imagem** (`data/results/metrics.csv`).
- **Gráfico de distribuição de diâmetros** (`data/results/distribuicao_geral.png`).

---

## Estrutura do Projeto

```text
timber_detection/
├── pyproject.toml                     # Configuração do pacote (layout src/) e CLI
├── main.py                            # Atalho de compatibilidade que chama o pacote
├── requirements.txt                   # Dependências Python fixadas do projeto
├── weights/
│   └── best.pt                        # Pesos do modelo YOLO treinado
├── src/
│   └── timber_detection/              # Pacote Python principal
│       ├── __init__.py                # API pública do pacote
│       ├── __main__.py                # CLI (`python -m timber_detection {image,video} [source]`)
│       ├── core/                      # Núcleo compartilhado entre imagem e vídeo
│       │   ├── __init__.py
│       │   ├── model.py               # BaseDetector e carregamento do modelo YOLO
│       │   ├── metrics.py             # Cálculo de diâmetros e anotação visual
│       │   ├── paths.py               # Caminhos padrão e resolução de diretórios
│       │   └── plotting.py            # Geração de histogramas e gráficos
│       ├── image/                     # Detector para imagens e diretórios de imagens
│       │   ├── __init__.py
│       │   └── detector.py            # Classe ImageDetector
│       └── video/                     # Detector para arquivos de vídeo
│           ├── __init__.py
│           └── detector.py            # Classe VideoDetector
└── data/
    ├── test_images/                   # Padrão recomendado para armazenar imagens
    └── results/                       # Resultados gerados pela execução
        ├── imagens_rotuladas/
        ├── metrics.csv
        └── distribuicao_geral.png
```

---

## Pré-requisitos e Instalação

### 1. Clonar o repositório

Abra o PowerShell na pasta onde deseja baixar o projeto e execute os comandos abaixo para clonar o repositório e entrar na pasta dele:

```powershell
# Baixa o código do repositório no GitHub 
git clone https://github.com/JhemersonLincon/timber_detection.git

# Entra na pasta do projeto recém-baixada 
cd timber_detection
```

### 2. Configurar o ambiente no Windows (PowerShell)

Para esta etapa, **é preciso estar dentro da pasta do projeto que foi aberta com o `cd timber`** no passo anterior:

```powershell
# Cria um ambiente virtual isolado
python -m venv .venv

# Ativa o ambiente virtual 
.\.venv\Scripts\Activate.ps1

# Atualiza o gerenciador de pacotes pip
python -m pip install --upgrade pip

# Instala todas as bibliotecas necessárias e o pacote local em modo editável
pip install -r requirements.txt
pip install -e . --no-deps
```

---

## Como Testar Novas Imagens Tiradas

### 1. Prepare a pasta com as novas fotos

Antes de rodar o código, **dentro da pasta do projeto (`timber/`)**, crie uma nova pasta dentro de `data/` (por exemplo, `data/novas_imagens/`) e copie para ela as fotos tiradas.

Boas práticas para as imagens de entrada:
- Coloque **apenas arquivos de imagem** dentro da pasta (sem subpastas ou arquivos auxiliares).
- Utilize **nomes únicos** para cada arquivo (as saídas rotuladas são salvas como `<nome_do_arquivo>.jpg`; arquivos com o mesmo nome e extensões diferentes sobrescreverão um ao outro).

### 2. Execute o script apontando para a nova pasta

Para executar os comandos abaixo, **é preciso estar na raiz do projeto (`timber/`, aberta com o `cd`)** e ter o ambiente virtual ativado (`.venv` visível no início da linha do terminal). O parâmetro `--path` espera um **caminho relativo à raiz do projeto**:

```powershell
# Executa a detecção de imagens apontando para data/novas_imagens
python -m timber_detection image data/novas_imagens

# Ou diretamente pelo comando CLI instalado com o pacote
timber-detection image data/novas_imagens

# Executa a detecção em vídeo
python -m timber_detection video data/meu_video.mp4

# Também funciona via main.py na raiz
python main.py image data/novas_imagens
```

Se as suas imagens estiverem na pasta padrão (`data/test_images/`), não é necessário passar `source`:

```powershell
# Executa a detecção usando a pasta padrão data/test_images/
python -m timber_detection image
```

### 3. Inspecione os resultados gerados

Durante a execução, o terminal exibe o progresso imagem a imagem:

```text
[1/10] foto_01.jpg | toras=185 | diâmetro médio=112.4 px
```

Ao concluir, verifique os arquivos em `data/results/`:
- **`data/results/imagens_rotuladas/*.jpg`**: confira visualmente se as toras foram detectadas corretamente e se há falsos positivos ou toras não detectadas. A contagem aparece no canto superior esquerdo (`Toras: <N>`).
- **`data/results/metrics.csv`**: contém uma linha por imagem com as colunas:
  - `caminho_imagem`
  - `caminho_imagem_rotulada`
  - `num_toras`
  - `diametro_medio_px`
  - `diametro_mediana_px`
  - `diametro_q1_px`
  - `diametro_q3_px`
- **`data/results/distribuicao_geral.png`**: gráfico com dois histogramas — distribuição do diâmetro médio por imagem e distribuição geral de todas as toras detectadas (com linhas de Média, Mediana, Q1 e Q3).

---

## Cuidados e Dicas para Novas Capturas

- **Ângulo da foto:** fotografe o mais **frontal/perpendicular** possível à face da pilha. O diâmetro é calculado como `(largura + altura) / 2` da caixa delimitadora; ângulos muito inclinados distorcem a proporção.
- **Unidade de medida:** todos os valores de diâmetro são em **pixels (`px`)**, variando conforme a resolução da câmera e a distância até a pilha.
- **Backup de resultados anteriores:** a pasta de saída `data/results/` é fixa. Antes de rodar um novo teste, salve ou mova os arquivos anteriores de `data/results/` se quiser preservá-los (especialmente `metrics.csv`, `distribuicao_geral.png` e `imagens_rotuladas/`).
- **Imagens sem toras detectadas:** o pipeline atual assume que as imagens contêm toras detectáveis. Evite incluir fotos vazias ou sem toras visíveis no lote de teste para não gerar erro ou valores nulos no histograma.
- **Ajuste de sensibilidade (opcional):** os parâmetros padrão do modelo ficam em `src/timber_detection/core/model.py` (e também podem ser passados por CLI via `--imgsz`, `--conf`, `--max-det` e `--batch`):
  - `imgsz=640` — resolução de inferência
  - `conf=0.4` — limiar mínimo de confiança
  - `max_det=1680` — número máximo de detecções por imagem/frame
  - `batch=4` — tamanho do lote (modo imagem)
  Caso novas imagens tenham muitas toras pequenas ou iluminação muito distinta, você pode ajustar esses argumentos na linha de comando ou em `src/timber_detection/core/model.py`.
