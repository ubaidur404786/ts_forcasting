# Deployment: Docker and CI (T15)

Everything here is local and free. Nothing has been deployed to a server.

## Docker (CPU)
The image contains code only. Data, weights and artifacts are mounted from your machine,
because they are gitignored and too large for the image.

```powershell
docker build -t forecast-sea .
docker run -p 8501:8501 -v ${PWD}/models:/app/models -v ${PWD}/data:/app/data -v ${PWD}/artifacts:/app/artifacts forecast-sea
```
Then open http://localhost:8501. To run the FastAPI service instead:
```powershell
docker run -p 8000:8000 -v ${PWD}/models:/app/models -v ${PWD}/data:/app/data forecast-sea uvicorn api.main:app --host 0.0.0.0 --port 8000
```
The image uses CPU PyTorch. GPU in Docker would need the NVIDIA container toolkit and is not set up.

## Continuous integration
`.github/workflows/ci.yml` runs `pytest` on every push and pull request (Ubuntu, Python 3.11, CPU torch).
CI has no data or saved models, so it runs only the synthetic-data tests;
`tests/test_api.py` skips itself when the saved bundle is missing.

## Docs index
| File | Content |
|---|---|
| [setup.md](setup.md) | Local install (Windows, CUDA) |
| [dataset_guide.md](dataset_guide.md) | Datasets and preparation |
| [architecture.md](architecture.md) | Model and evidence design |
| [dashboard_guide.md](dashboard_guide.md) | Dashboard pages |
| [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) | What is done, measured results, limits |
| [PLAN.md](PLAN.md) | Phase checklist |
