# CellScan — Nuclei Segmentation AI (Backend)

Back end of **CellScan**, my undergraduate thesis (TCC) in Information Systems at IF Sul de Minas. It is a Flask API for detecting nuclei and analyzing their morphometry in microscopy images. Processing uses StarDist's pre-trained `2D_versatile_he` model, and the API can be consumed by the React front end or any authorized HTTP client.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%202.15-FF6F00?logo=tensorflow&logoColor=white)
![StarDist](https://img.shields.io/badge/StarDist-2D__versatile__he-8A2BE2)
![Azure](https://img.shields.io/badge/Azure%20App%20Service%20%2B%20Blob-0078D4?logo=microsoftazure&logoColor=white)
![CI](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)

> 🔗 **Front end:** [Nuclei-Segmentation-AI-Front](https://github.com/Mateus-Oliveira-Monteiro/Nuclei-Segmentation-AI-Front)

> [!NOTE]
> **Project status: offline.** The platform ran on Microsoft Azure (App Service, Static Web Apps and Blob Storage) during the thesis. The cloud resources were shut down afterwards to avoid ongoing costs, so there is no live demo. The cloud architecture is kept documented below, and the project can still be run locally.

## 🎓 Undergraduate thesis (TCC)

**"CellScan": implementation of an AI-based platform for the automated quantification of cells in microscopy images**
Mateus Oliveira Monteiro · Advisor: Prof. Dr. Matheus Eloy Franco · IFSULDEMINAS, Machado campus · 2026

The project started from a real need of a PhD researcher at Unicamp who had to count and measure nuclei in her microscopy images by hand. CellScan wraps the StarDist2D model in a web platform that health professionals can use from the browser, with no programming and no local installation. In tests with the researcher's four images, the full analysis took between 30 seconds and 2 minutes per image. CellScan is a support tool for image analysis, not a diagnostic system.

| Document | Format |
|---|---|
| 📄 [Full thesis text](docs/tcc/CellScan_TCC_Mateus_Monteiro.pdf) | PDF (Portuguese) |
| 🖥️ [Defense presentation](docs/tcc/CellScan_TCC_Presentation.pdf) | PDF (Portuguese) |
| 📎 [Defense presentation — original file](docs/tcc/CellScan_TCC_Presentation.pptx) | PowerPoint |

<p align="center"><a href="docs/tcc/CellScan_TCC_Presentation.pdf"><img src="docs/tcc/presentation_cover.png" width="70%" alt="CellScan thesis presentation cover"></a></p>

## Real result

Segmentation of **Campo 3** (field 3): **226 nuclei detected**. From left to right: the original image, the overlay with each nucleus colored, and the label map.

![Segmentation result for Campo 3](static/results/campo_3_result.png)

<p align="center"><img src="static/results/campo_3_histogram.png" width="55%" alt="Distribution of nucleus areas"></p>

## Cloud architecture (as deployed during the thesis)

```mermaid
flowchart LR
    U([User]) --> F["React front end<br/>(Azure Static Web Apps)"]
    F -- "Bearer token" --> A
    subgraph Azure["Azure App Service"]
        A["Flask API + Gunicorn"] --> M["StarDist2D<br/>2D_versatile_he<br/>(loaded once)"]
        M --> P["regionprops<br/>area · diameter · solidity · centroid"]
        P --> G["overlay + histogram<br/>matplotlib"]
    end
    G --> B[("Azure Blob Storage<br/>or local disk")]
    B -- "URLs + statistics (JSON)" --> F
    GH["GitHub Actions"] -. deploy .-> Azure
```

```mermaid
sequenceDiagram
    participant F as Front end
    participant A as Flask API
    participant S as StarDist
    participant B as Blob Storage
    F->>A: POST /api/login {password}
    A-->>F: signed token
    F->>A: POST /api/upload-and-segment (TIFF/PNG/JPEG ≤ 50 MB)
    A->>A: validate extension, normalize image
    A->>S: predict_instances(computed n_tiles)
    S-->>A: labels per nucleus
    A->>A: morphometry + overlay + histogram + CSV
    A->>B: upload artifacts
    A-->>F: nuclei_count, statistics, URLs
```

## Architecture

The back end is responsible for:

1. Authenticating the user and issuing signed session tokens.
2. Receiving a predefined image or a file uploaded by the user.
3. Loading and normalizing the image for the StarDist2D model.
4. Splitting inference into tiles automatically computed with `n_tiles`.
5. Generating labels for each detected nucleus.
6. Computing area, equivalent diameter, solidity and centroids.
7. Generating an overlay image and an area histogram.
8. Storing the results in Azure Blob Storage, or on local disk when Azure is not configured.
9. Returning URLs, statistics and a sample of the data as JSON.

The model is loaded once when the process starts. The first startup may download StarDist's weights.

## Processing flow

### Predefined image

The client sends the identifier of an image registered in `AVAILABLE_IMAGES`. The back end finds the file in `tiff images/`, runs the segmentation and publishes the results.

### Upload

The client sends a TIFF, PNG or JPEG file in the multipart field `file`. The back end:

- validates the extension;
- enforces the 50 MB limit;
- saves the file temporarily;
- processes the image;
- sends only the results to the configured storage;
- deletes the temporary file at the end of processing.

### Tiled inference

The back end does not use `predict_instances_big`. The `get_prediction_tiles` function computes the number of tiles from `PREDICTION_TILE_SIZE`, currently 1024 pixels. For example, a `938 x 1252` image uses `n_tiles=(1, 2, 1)`. This prevents the internal rounding of `block_size` from exceeding the image dimensions.

## Structure

```text
.
├── app.py                         # Flask API, authentication and processing
├── azure_storage.py               # Upload to Azure Blob or local fallback
├── nuclei_segmentation.py         # Offline analysis
├── requirements.txt               # Python dependencies
├── procfile                       # Startup command on Azure
├── .env.example                   # Configuration template without secrets
├── static/results/                # Local results generated by the API
├── tiff images/                   # Predefined images
└── nuclei_analysis_results.csv    # Sample offline output
```

## Requirements

- Python 3.11 or a version compatible with TensorFlow 2.15.
- Enough memory for TensorFlow and StarDist.
- The dependencies in `requirements.txt`.
- Azure credentials set only through environment variables when Blob Storage is used.

## Local installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env` locally with your environment's values. This file must not be committed or copied into documentation.

## Running locally

```bash
source .venv/bin/activate
python app.py
```

By default the API is available at `http://localhost:5000`.

To run with Gunicorn:

```bash
gunicorn -b 0.0.0.0:5000 app:app --timeout 300
```

## Environment configuration

Use `.env.example` only as a reference. Real values must be set in Azure App Service Configuration or in a secrets manager.

| Variable | Required | Purpose |
| --- | --- | --- |
| `AZURE_STORAGE_CONNECTION_STRING` | For Blob Storage | Private connection to the storage account. |
| `AZURE_CONTAINER_NAME` | Recommended | Name of the results container. |
| `PORT` | No | Local port or one set by the environment. |
| `FLASK_DEBUG` | No | Must stay disabled in production. |
| `ADMIN_PASSWORD` | Yes | Access password, provided only in the environment. |
| `SECRET_KEY` | Yes | Private key used to sign tokens. |

Never put real connection strings, passwords, tokens or keys in the README, code, commits, logs or curl examples.

## Authentication

Access to the processing endpoints requires the header:

```text
Authorization: Bearer <SESSION_TOKEN>
```

The client gets the token after a successful login at `POST /api/login`. The password is not documented and is never returned by the API. The front end keeps the token in the browser's local storage and sends it with protected requests.

## API

### `POST /api/login`

Validates the credential provided by the client and returns a session token.

Request:

```json
{"password": "<VALUE_PROVIDED_OUTSIDE_THE_REPOSITORY>"}
```

Success response:

```json
{"success": true, "token": "<SESSION_TOKEN>"}
```

Do not log this payload or include it with real values in documentation.

### `GET /api/verify-token`

Validates the token sent in the `Authorization` header. Returns status 200 when the session is valid and 401 when it has expired or is invalid.

### `GET /api/health`

Returns the API status, model availability, storage status and the names of the predefined images. No authentication required.

### `GET /api/images`

Lists the images registered in `AVAILABLE_IMAGES` and whether each file exists. Requires authentication.

### `POST /api/segment`

Processes a predefined image. Requires authentication and receives JSON:

```json
{"image_name": "Campo 3"}
```

### `POST /api/upload-and-segment`

Processes a file uploaded by the user. Requires authentication and receives multipart/form-data:

```text
file=<TIFF, PNG or JPEG file>
```

### `POST /api/segment-base64`

Processes a predefined image and returns a Base64 visualization. An alternative for clients that don't want to consume the static files directly.

### `GET /static/results/<file>`

Serves locally generated result images. When Azure Blob Storage is configured, the returned URLs usually point to the remote storage.

### `GET /api/download/<file>`

Forces the download of a locally served result file.

## Segmentation response

The segmentation endpoints return, among other fields:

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
  "result_image_url": "<OVERLAY_URL>",
  "histogram_url": "<HISTOGRAM_URL>",
  "csv_download_url": "<CSV_URL>",
  "nuclei_data": []
}
```

`nuclei_data` contains at most the first 100 nuclei to avoid oversized responses. The CSV provided by the back end contains the full computed set.

## Predefined images

To add an image:

1. Put the file in `tiff images/`.
2. Add a new entry to `AVAILABLE_IMAGES` in `app.py`.
3. Make sure the name sent by the front end matches the registered key.
4. Restart the API to load the new configuration.

## Offline analysis

The `nuclei_segmentation.py` script runs the same inference locally and saves the properties to a CSV.

1. Set `IMAGE_NAME` in the script.
2. Make sure the image exists in `tiff images/`.
3. Run:

```bash
python nuclei_segmentation.py
```

## Deploying to Azure App Service

> These are the steps that were used to publish the back end during the thesis. The Azure resources are currently shut down.

1. Publish the repository or set up the CI/CD pipeline.
2. Set the environment variables in App Service Configuration.
3. Do not include `.env` or sensitive values in the published artifact.
4. Use the command defined in `procfile`:

```text
gunicorn -b 0.0.0.0:5000 app:app --timeout 300
```

5. Check `GET /api/health` after startup.
6. Use the logs only for diagnostics; never print credentials, tokens or connection strings.

## Performance and limitations

- The first startup may download StarDist's weights.
- CPU inference can take longer than GPU inference.
- Larger images increase memory use and processing time.
- The upload limit is 50 MB.
- Temporary upload files are removed after processing.
- The local results fallback is not recommended for environments that need persistence; prefer Azure Blob Storage.

## Operational security

- Keep `ADMIN_PASSWORD` and `SECRET_KEY` out of the repository.
- Use long, unique values for private variables.
- Rotate compromised credentials immediately.
- Restrict CORS in production to the front end's domain when the environment is ready.
- Disable debug in production.
- Never use the example values as real credentials.
