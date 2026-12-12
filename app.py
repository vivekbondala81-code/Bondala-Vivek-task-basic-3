"""Local FastAPI interface; no online crawling or external data transmission."""
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from checker import scan

app = FastAPI(title='TextMatch — similarity screening')
ROOT=Path(__file__).resolve().parent

class CompareRequest(BaseModel):
    query: str = Field(max_length=8000)
    sources: dict[str,str]
    threshold: float = Field(default=75, ge=0, le=100)

@app.get('/',response_class=HTMLResponse)
def home():
    return (ROOT/'static/index.html').read_text(encoding='utf-8')

@app.get('/health')
def health(): return {'status':'ok'}

@app.get('/api/examples')
def examples():
    import json
    return json.loads((ROOT/'data/cases.json').read_text(encoding='utf-8'))

@app.post('/api/check')
def check(payload:CompareRequest):
    try: return scan(payload.query,payload.sources,payload.threshold)
    except ValueError as exc: raise HTTPException(400,str(exc)) from exc

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000)
