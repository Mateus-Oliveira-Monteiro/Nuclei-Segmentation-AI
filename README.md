# Nuclei Segmentation AI - Backend

API Flask para deteccao e analise morfometrica de nucleos em imagens de microscopia. O processamento usa o modelo pre-treinado `2D_versatile_he` do StarDist e pode ser consumido pelo frontend React ou por qualquer cliente HTTP autorizado.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%202.15-FF6F00?logo=tensorflow&logoColor=white)
![StarDist](https://img.shields.io/badge/StarDist-2D__versatile__he-8A2BE2)
![Azure](https://img.shields.io/badge/Azure%20App%20Service%20%2B%20Blob-0078D4?logo=microsoftazure&logoColor=white)
![CI](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)

> 🔗 **Demo:** [nuclei-segmentation-ai-front.vercel.app](https://nuclei-segmentation-ai-front.vercel.app) · **Front-end:** [Nuclei-Segmentation-AI-Front](https://github.com/Mateus-Oliveira-Monteiro/Nuclei-Segmentation-AI-Front)

## Resultado real

Segmentação do **Campo 3**: **226 núcleos detectados**. Da esquerda para a direita estão a imagem original, o overlay com cada núcleo colorido e o mapa de rótulos.

![Resultado da segmentação do Campo 3](static/results/campo_3_result.png)

<p align="center"><img src="static/results/campo_3_histogram.png" width="55%" alt="Distribuição das áreas dos núcleos"></p>

## Visão geral da arquitetura

```mermaid
flowchart LR
    U([Usuário]) --> F["Front-end React<br/>(Vercel / Azure SWA)"]
    F -- "Bearer token" --> A
    subgraph Azure["Azure App Service"]
        A["API Flask + Gunicorn"] --> M["StarDist2D<br/>2D_versatile_he<br/>(carregado 1x)"]
        M --> P["regionprops<br/>área · diâmetro · solidez · centróide"]
        P --> G["overlay + histograma<br/>matplotlib"]
    end
    G --> B[("Azure Blob Storage<br/>ou disco local")]
    B -- "URLs + estatísticas (JSON)" --> F
    GH["GitHub Actions"] -. deploy .-> Azure
```

```mermaid
sequenceDiagram
    participant F as Front-end
    participant A as API Flask
    participant S as StarDist
    participant B as Blob Storage
    F->>A: POST /api/login {senha}
    A-->>F: token assinado
    F->>A: POST /api/upload-and-segment (TIFF/PNG/JPEG ≤ 50 MB)
    A->>A: valida extensão, normaliza imagem
    A->>S: predict_instances(n_tiles calculado)
    S-->>A: labels por núcleo
    A->>A: morfometria + overlay + histograma + CSV
    A->>B: upload dos artefatos
    A-->>F: nuclei_count, statistics, URLs
```

## Arquitetura

O backend e responsavel por:

1. Autenticar o usuario e emitir tokens de sessao assinados.
2. Receber uma imagem predefinida ou um arquivo enviado pelo usuario.
3. Carregar e normalizar a imagem para o modelo StarDist2D.
4. Dividir a inferencia em tiles calculados automaticamente com `n_tiles`.
5. Gerar labels para cada nucleo detectado.
6. Calcular area, diametro equivalente, solidez e centroides.
7. Gerar uma imagem de overlay e um histograma de areas.
8. Armazenar os resultados no Azure Blob Storage ou no disco local quando o Azure nao estiver configurado.
9. Retornar URLs, estatisticas e uma amostra dos dados em JSON.

O modelo e carregado uma vez durante a inicializacao do processo. A primeira inicializacao pode baixar os pesos do StarDist.

## Fluxo de processamento

### Imagem predefinida

O cliente envia o identificador de uma imagem cadastrada em `AVAILABLE_IMAGES`. O backend localiza o arquivo em `tiff images/`, executa a segmentacao e publica os resultados.

### Upload

O cliente envia um arquivo nos formatos TIFF, PNG ou JPEG pelo campo multipart `file`. O backend:

- valida a extensao;
- aplica o limite de 50 MB;
- salva o arquivo temporariamente;
- processa a imagem;
- envia somente os resultados para o armazenamento configurado;
- exclui o arquivo temporario ao final do processamento.

### Inferencia em tiles

O backend nao usa `predict_instances_big`. A funcao `get_prediction_tiles` calcula a quantidade de tiles a partir de `PREDICTION_TILE_SIZE`, atualmente 1024 pixels. Por exemplo, uma imagem com dimensoes `938 x 1252` usa `n_tiles=(1, 2, 1)`. Isso evita que o arredondamento interno de `block_size` ultrapasse a dimensao da imagem.

## Estrutura

```text
.
├── app.py                         # API Flask, autenticacao e processamento
├── azure_storage.py               # Upload para Azure Blob ou fallback local
├── nuclei_segmentation.py         # Analise offline
├── requirements.txt               # Dependencias Python
├── procfile                       # Comando de inicializacao no Azure
├── .env.example                   # Modelo de configuracao sem segredos
├── static/results/                # Resultados locais gerados pela API
├── tiff images/                   # Imagens predefinidas
└── nuclei_analysis_results.csv    # Exemplo de saida offline
```

## Requisitos

- Python 3.11 ou versao compativel com TensorFlow 2.15.
- Ambiente com memoria suficiente para TensorFlow e StarDist.
- Dependencias de `requirements.txt`.
- Credenciais do Azure configuradas somente por variaveis de ambiente quando o Blob Storage for utilizado.

## Instalacao local

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Preencha o `.env` localmente com os valores do seu ambiente. Esse arquivo nao deve ser versionado ou copiado para a documentacao.

## Execucao local

```bash
source .venv/bin/activate
python app.py
```

Por padrao, a API fica disponivel em `http://localhost:5000`.

Para executar com Gunicorn:

```bash
gunicorn -b 0.0.0.0:5000 app:app --timeout 300
```

## Configuracao por ambiente

Use `.env.example` apenas como referencia. Os valores reais devem ser cadastrados no Azure App Service Configuration ou em um gerenciador de segredos.

| Variavel | Obrigatoria | Finalidade |
| --- | --- | --- |
| `AZURE_STORAGE_CONNECTION_STRING` | Para Blob Storage | Conexao privada com a conta de armazenamento. |
| `AZURE_CONTAINER_NAME` | Recomendada | Nome do container de resultados. |
| `PORT` | Nao | Porta local ou definida pelo ambiente. |
| `FLASK_DEBUG` | Nao | Deve permanecer desativada em producao. |
| `ADMIN_PASSWORD` | Sim | Senha de acesso, fornecida somente no ambiente. |
| `SECRET_KEY` | Sim | Chave privada usada para assinar tokens. |

Nunca coloque connection strings, senhas, tokens ou chaves reais em README, codigo, commits, logs ou exemplos de curl.

## Autenticacao

O acesso aos endpoints de processamento exige o header:

```text
Authorization: Bearer <TOKEN_DE_SESSAO>
```

O token e obtido pelo cliente apos uma autenticacao bem-sucedida em `POST /api/login`. A senha nao e documentada nem retornada pela API. O frontend guarda o token no armazenamento local do navegador e o envia nas requisicoes protegidas.

## API

### `POST /api/login`

Valida a credencial fornecida pelo cliente e retorna um token de sessao.

Request:

```json
{"password": "<VALOR_FORNECIDO_FORA_DO_REPOSITORIO>"}
```

Resposta de sucesso:

```json
{"success": true, "token": "<TOKEN_DE_SESSAO>"}
```

Nao registre esse payload em logs nem o inclua em documentacao com valores reais.

### `GET /api/verify-token`

Valida o token enviado no header `Authorization`. Retorna status 200 quando a sessao e valida e 401 quando expirou ou e invalida.

### `GET /api/health`

Retorna o estado da API, a disponibilidade do modelo, o status do armazenamento e os nomes das imagens predefinidas. Nao exige autenticacao.

### `GET /api/images`

Lista as imagens cadastradas em `AVAILABLE_IMAGES` e informa se cada arquivo existe. Exige autenticacao.

### `POST /api/segment`

Processa uma imagem predefinida. Exige autenticacao e recebe JSON:

```json
{"image_name": "Campo 3"}
```

### `POST /api/upload-and-segment`

Processa um arquivo enviado pelo usuario. Exige autenticacao e recebe multipart/form-data:

```text
file=<arquivo TIFF, PNG ou JPEG>
```

### `POST /api/segment-base64`

Processa uma imagem predefinida e retorna uma visualizacao em Base64. E uma alternativa para clientes que nao desejam consumir os arquivos estaticos diretamente.

### `GET /static/results/<arquivo>`

Serve imagens de resultado geradas localmente. Quando o Azure Blob Storage esta configurado, as URLs retornadas normalmente apontam para o armazenamento remoto.

### `GET /api/download/<arquivo>`

Forca o download de um arquivo de resultado servido localmente.

## Resposta de segmentacao

Os endpoints de segmentacao retornam, entre outros campos:

```json
{
  "success": true,
  "image_name": "Campo 3",
  "nuclei_count": 226,
  "statistics": {
    "mean_area": 0,
    "median_area": 0,
    "min_area": 0,
    "max_area": 0,
    "std_area": 0,
    "mean_solidity": 0,
    "mean_diameter": 0
  },
  "result_image_url": "<URL_DO_OVERLAY>",
  "histogram_url": "<URL_DO_HISTOGRAMA>",
  "csv_download_url": "<URL_DO_CSV>",
  "nuclei_data": []
}
```

`nuclei_data` contem no maximo os primeiros 100 nucleos para evitar respostas excessivamente grandes. O CSV disponibilizado pelo backend contem o conjunto completo calculado.

## Imagens predefinidas

Para adicionar uma imagem:

1. Coloque o arquivo em `tiff images/`.
2. Adicione um novo item em `AVAILABLE_IMAGES` dentro de `app.py`.
3. Garanta que o nome enviado pelo frontend coincida com a chave cadastrada.
4. Reinicie a API para carregar a nova configuracao.

## Analise offline

O script `nuclei_segmentation.py` executa a mesma ideia de inferencia local e salva as propriedades em CSV.

1. Ajuste `IMAGE_NAME` no script.
2. Confirme que a imagem existe em `tiff images/`.
3. Execute:

```bash
python nuclei_segmentation.py
```

## Deploy no Azure App Service

1. Publique o repositorio ou configure o pipeline de CI/CD.
2. Configure as variaveis de ambiente no App Service Configuration.
3. Nao inclua `.env` ou valores sensiveis no artefato publicado.
4. Use o comando definido em `procfile`:

```text
gunicorn -b 0.0.0.0:5000 app:app --timeout 300
```

5. Verifique `GET /api/health` depois da inicializacao.
6. Consulte os logs apenas para diagnostico; nao imprima credenciais, tokens ou connection strings.

## Desempenho e limitacoes

- A primeira inicializacao pode baixar os pesos do StarDist.
- Inferencia em CPU pode levar mais tempo do que em GPU.
- Imagens maiores aumentam o uso de memoria e o tempo de processamento.
- O limite de upload e 50 MB.
- Os arquivos temporarios de upload sao removidos apos o processamento.
- O fallback local de resultados nao e recomendado para ambientes que exigem persistencia; prefira Azure Blob Storage.

## Seguranca operacional

- Mantenha `ADMIN_PASSWORD` e `SECRET_KEY` fora do repositorio.
- Use valores longos e unicos para as variaveis privadas.
- Rotacione credenciais comprometidas imediatamente.
- Restrinja CORS em producao ao dominio do frontend quando o ambiente estiver pronto para isso.
- Desative debug em producao.
- Nao use os valores de exemplo como credenciais reais.
