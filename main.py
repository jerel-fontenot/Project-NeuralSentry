import time
import json
import logging.config
import os
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI, HTTPException, Body, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from src.engine import ModelEngine
from src.workers import WorkerManager

logger = logging.getLogger("NeuralSentry.Worker")

def get_ip_or_header(request: Request):
    return request.headers.get("X-Real-IP") or get_remote_address(request)

limiter = Limiter(key_func=get_ip_or_header, strategy="moving-window")
engine = ModelEngine(size_mb=1)
worker_manager = WorkerManager()

@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs("logs", exist_ok=True)
    if os.path.exists("logging_config.json"):
        with open("logging_config.json", "r") as f:
            logging.config.dictConfig(json.load(f))
            
    engine.create_shared_buffer()
    worker_manager.start()
    app.state.pool_limiter = anyio.CapacityLimiter(3)
    app.state.limiter = limiter 
    yield
    worker_manager.stop()
    engine.cleanup()

app = FastAPI(lifespan=lifespan)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.exception_handler(RateLimitExceeded)
async def custom_rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(status_code=429, content={"detail": "Too many requests. Slow down, Red Teamer."})

@app.post("/process-ai")
@limiter.limit("5/minute")
async def process_ai_request(request: Request, text_input: str = Body(..., embed=True)):
    start_total = time.perf_counter() # Start the master clock
    
    logger.info(f"Received request ({len(text_input)} chars)")
    
    async with app.state.pool_limiter:
        # Pre-check logic
        if engine.detect_injection(text_input):
            return {"status": "blocked", "result": {"label": "KEYWORD_MATCH"}}
        
        # Write and Schedule
        data_length = engine.write_to_buffer(text_input)
        result = await worker_manager.schedule_task(data_length)
        
        total_ms = (time.perf_counter() - start_total) * 1000
        logger.info(f"Request Complete | Total Latency: {total_ms:.2f}ms | Worker: {result.get('worker_pid')}")
        
        return {
            "status": "success", 
            "result": result, 
            "total_latency_ms": round(total_ms, 2)
        }

@app.get("/health")
async def health():
    return {"status": "online"}