# Setup Instructions

These steps take you from a fresh checkout to a working local chatbot.

## 1. Create a Python virtual environment

Open a command prompt in `c:\Users\hp\Desktop\offline chatbot`.

```cmd
python -m venv .venv
.venv\Scripts\activate
```

## 2. Install Python dependencies

```cmd
pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Add CSV datasets

Create CSV files under the project `uploads` folder.

```cmd
mkdir uploads
```

Then place one or more `.csv` files inside `uploads`.

## 4. Start the backend service

The backend expects Ollama to be running locally.

```cmd
python main.py
```

Or run with Uvicorn directly:

```cmd
uvicorn main:app --reload --host 0.0.0.0 --port 8100
```

## 5. Launch the frontend

Open a second command prompt and run a simple static server from the `frontend` folder.

```cmd
cd frontend
python -m http.server 8000
```

Then open:

```
http://localhost:8000
```

## 6. Test the application

- Select a dataset from the dropdown
- Ask a question in the chat box
- The backend will stream the answer back to the UI

## 7. Common checks

- Ensure Ollama is available at `http://localhost:11434`
- Ensure the model names in `config.py` are correct
- Ensure the dataset filenames are `.csv` and readable

## Notes

- The backend uses `uploads/` relative to the project root.
- Chat history is stored in memory and resets when the backend restarts.
- The frontend communicates with backend API endpoints using SSE.
