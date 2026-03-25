import time
import json
import logging.config
import os
import asyncio
import anyio
import psutil
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, Body, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from src.engine import ModelEngine
from src.workers import WorkerManager, WorkerPool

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
    app.state.pool_limiter = anyio.CapacityLimiter(worker_manager.num_workers)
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

# main.py
@app.websocket("/ws/monitor")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    # Cache objects OUTSIDE the loop so cpu_percent() has a baseline
    monitored_processes = {} 

    try:
        while True:
            # 1. Discover PIDs via psutil relationship
            current_pids = worker_manager.get_worker_pids()
            
            for pid in current_pids:
                if pid not in monitored_processes:
                    try:
                        p = psutil.Process(pid)
                        p.cpu_percent() # Seed the first reading
                        monitored_processes[pid] = p
                    except: continue

            # 2. Collect Real Stats
            worker_stats = []
            for i, (pid, p) in enumerate(list(monitored_processes.items())):
                try:
                    if p.is_running():
                        worker_stats.append({
                            "id": i,
                            "cpu": p.cpu_percent(), # This will now be > 0
                            "mem": p.memory_info().rss / 1024**2
                        })
                except:
                    del monitored_processes[pid]

            # 3. Send to GUI
            await websocket.send_json({
                "workers": worker_stats,
                "shm_usage": engine.get_buffer_size() / 1024**2 
            })
            await asyncio.sleep(1)
    except Exception as e:
        logger.error(f"WebSocket Error: {e}")