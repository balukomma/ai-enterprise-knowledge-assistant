# AI demo

Requires Python 3.11+, Node.js 22 and a Gemini API key from https://aistudio.google.com/apikey. Use only synthetic or non-sensitive data. Local single-user demo, not production-ready.

## Windows PowerShell
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```
In a second terminal from the project folder:
```powershell
cd frontend
npm install
npm run dev
```
Open http://localhost:5173. API docs: http://localhost:8000/docs.

## Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
These are basic API tests, not live model evaluation. Manually test supported and unsupported questions or varied ticket categories and record expected vs actual outputs. Model availability and quotas depend on your account; edit .env if necessary.

## Docker
With Docker Desktop running and .env configured: `docker compose up --build`. Open http://localhost:8080. Run one project at a time because ports overlap.

## Application Screenshots

### Application Homepage
![Homepage](screenshots/homepage.png)

### AI-Powered RAG Answer with Source Citations
![RAG Answer](screenshots/rag-answer.png)

### FastAPI Swagger Documentation
![Swagger API](screenshots/swagger.png)

### Automated Testing Results
![Pytest Results](screenshots/testing.png)
