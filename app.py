import os
import asyncio
from typing import List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ============================
# Config
# ============================
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama3-8b-8192")

# ============================
# FastAPI setup
# ============================
app = FastAPI(title="LLM Dataset Generator (Groq)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================
# Schemas
# ============================
TASK_PRESETS = {
    "summarization": "You are a helpful assistant. Summarize the user's RAW TEXT in 1-3 concise sentences. Output only the summary.",
    "qa": "You are a helpful assistant. Read the RAW TEXT and answer a single clear question about it. If unclear, answer with the best guess in one sentence.",
    "paraphrase": "You are a helpful assistant. Paraphrase the RAW TEXT to be clearer and simpler while preserving meaning.",
}

class GenerateRequest(BaseModel):
    task_type: str = Field(example="summarization")
    prompt_template: str = Field(
        example="Summarize the following text in 1-2 sentences. Text: {raw_text}"
    )
    raw_text: str
    model: Optional[str] = Field(default=DEFAULT_MODEL)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_samples: int = Field(default=200, ge=1, le=2000)
    split_mode: str = Field(default="lines", description="lines | paragraphs")
    min_chars: int = Field(default=10, ge=1, le=10000, description="Ignore chunks shorter than this")

class DatasetItem(BaseModel):
    id: str
    prompt: str
    completion: str

class GenerateResponse(BaseModel):
    dataset: List[DatasetItem]
    count: int

# ============================
# Helpers
# ============================

def split_raw_text(raw_text: str, split_mode: str = "lines", min_chars: int = 10) -> List[str]:
    if split_mode == "paragraphs":
        chunks = [p.strip() for p in raw_text.split("\n\n")]
    else:
        # default: split per non-empty line
        chunks = [ln.strip() for ln in raw_text.splitlines()]
    return [c for c in chunks if len(c) >= min_chars]


def build_prompt(task_type: str, prompt_template: str, raw_chunk: str) -> str:
    # If the template doesn't include {raw_text}, append RAW TEXT instruction.
    templ = prompt_template or TASK_PRESETS.get(task_type, TASK_PRESETS["summarization"])  # fallback
    if "{raw_text}" not in templ:
        templ = templ.strip() + "\n\nRAW TEXT: {raw_text}"
    return templ.replace("{raw_text}", raw_chunk)


async def call_groq(model: str, system_prompt: str, user_prompt: str, temperature: float) -> str:
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not set in the environment.")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(GROQ_API_URL, headers=headers, json=payload)
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Unexpected Groq response format: {e}")

# ============================
# Routes
# ============================

@app.get("/health")
async def health():
    return {"ok": True, "model": DEFAULT_MODEL}

@app.post("/generate-dataset", response_model=GenerateResponse)
async def generate_dataset(req: GenerateRequest):
    # Prep system prompt by task
    system_prompt = TASK_PRESETS.get(req.task_type, TASK_PRESETS["summarization"])

    # Split input into chunks
    chunks = split_raw_text(req.raw_text, req.split_mode, req.min_chars)
    if not chunks:
        raise HTTPException(status_code=400, detail="No valid chunks found. Check split mode and min_chars.")

    chunks = chunks[: req.max_samples]

    # Build prompts
    prompts = [build_prompt(req.task_type, req.prompt_template, ch) for ch in chunks]

    # Call Groq in parallel (bounded)
    semaphore = asyncio.Semaphore(8)  # avoid flooding

    async def generate_one(i: int, user_prompt: str) -> DatasetItem:
        async with semaphore:
            completion = await call_groq(
                req.model or DEFAULT_MODEL,
                system_prompt,
                user_prompt,
                req.temperature,
            )
            return DatasetItem(id=f"sample_{i+1}", prompt=user_prompt, completion=completion)

    items: List[DatasetItem] = await asyncio.gather(*[generate_one(i, p) for i, p in enumerate(prompts)])

    return GenerateResponse(dataset=items, count=len(items))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
