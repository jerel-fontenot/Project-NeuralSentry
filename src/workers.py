import time
import multiprocessing
import os
import logging
import logging.config
import asyncio
import json
import numpy as np
import onnxruntime as ort
import psutil
from src.engine import ModelEngine
from concurrent.futures import ProcessPoolExecutor
from transformers import AutoTokenizer
from multiprocessing import Manager

logger = logging.getLogger("NeuralSentry.Worker")

# Global state for the worker process (initialized once per worker)
worker_engine = None
onnx_session = None
tokenizer = None

class WorkerManager:
    def __init__(self, num_workers=None):
        self.num_workers = num_workers or max(1, (os.cpu_count() or 1) - 1)
        self.executor = None
        self._main_pid = os.getpid()

    def start(self):
        ctx = multiprocessing.get_context('spawn')
        self.executor = ProcessPoolExecutor(
            max_workers=self.num_workers,
            mp_context=ctx,
            initializer=self._initialize_worker
        )

        logger.debug("FORCE START: Submit dummy tasks to force workers to spawn immediately")
        for _ in range(self.num_workers):
            self.executor.submit(time.sleep, 0.01)
        logger.info(f"Started Worker Pool with {self.num_workers} workers.")

    @staticmethod
    def _initialize_worker():
        """Runs once per worker process to load the ONNX model and tokenizer."""
        # Ensure we have access to the global variables in this process
        global worker_engine, onnx_session, tokenizer
        
        # 1. Load Logging Configuration
        if os.path.exists("logging_config.json"):
            with open("logging_config.json", "r") as f:
                # This call now works because we imported logging.config
                logging.config.dictConfig(json.load(f))
        
        worker_logger = logging.getLogger("NeuralSentry.Worker")
        worker_logger.info(f"Worker {os.getpid()} starting initialization...")

        try:
            # 2. Attach to Shared Memory
            from src.engine import ModelEngine
            worker_engine = ModelEngine()
            worker_engine.attach_to_buffer()
            
            # 3. Load Tokenizer
            model_path = "models/injection_detector"
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            # 4. Initialize ONNX Session
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = 1 
            
            onnx_file = os.path.join(model_path, "model.onnx")
            onnx_session = ort.InferenceSession(
                onnx_file, 
                sess_options, 
                providers=["CPUExecutionProvider"]
            )
            worker_logger.info(f"Worker {os.getpid()} successfully initialized.")
            
        except Exception as e:
            with open("worker_error.log", "a") as f:
                f.write(f"Worker {os.getpid()} error: {str(e)}\n")
            raise e
        
    def get_worker_pids(self):
        """Finds all child processes of the main app"""
        try:
            parent = psutil.Process(self._main_pid)
            return [child.pid for child in parent.children(recursive=True)]
        except:
            return []
        
    async def schedule_task(self, data_length: int):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, self._run_inference, data_length)

    @staticmethod
    def _run_inference(data_length: int):
        """The core Zero-Copy inference step with dynamic input filtering."""
        worker_logger = logging.getLogger("NeuralSentry.Worker")
        try:
            # --- PHASE 1: SHM READ ---
            start_transfer = time.perf_counter()
            input_text = worker_engine.read_from_buffer(data_length)
            transfer_ms = (time.perf_counter() - start_transfer) * 1000

            # --- PHASE 2: AI INFERENCE ---
            start_inference = time.perf_counter()
            
            # Tokenization
            inputs = tokenizer(input_text, return_tensors="np", truncation=True, max_length=512)
            model_inputs = {i.name for i in onnx_session.get_inputs()}
            onnx_inputs = {k: v.astype(np.int64) for k, v in inputs.items() if k in model_inputs}
            
            # ORT Execution
            outputs = onnx_session.run(None, onnx_inputs)
            inference_ms = (time.perf_counter() - start_inference) * 1000

            # Process Logits
            logits = outputs[0]
            prediction = int(np.argmax(logits, axis=1)[0])
            
            worker_logger.info(
                f"Worker {os.getpid()} | SHM Read: {transfer_ms:.2f}ms | Inference: {inference_ms:.2f}ms"
            )

            return {
                "label": "INJECTION_ATTACK" if prediction == 1 else "SAFE",
                "blocked": True if prediction == 1 else False,
                "confidence": float(np.max(np.exp(logits) / np.sum(np.exp(logits)))),
                "performance": {
                    "shm_read_ms": round(transfer_ms, 3),
                    "inference_ms": round(inference_ms, 3)
                },
                "worker_pid": os.getpid()
            }
        except Exception as e:
            worker_logger.error(f"Inference error in worker {os.getpid()}: {e}")
            return {"status": "failed", "error": str(e)}

    def stop(self):
        if self.executor:
            self.executor.shutdown(wait=True)
            logger.info("Process Pool shut down.")

class WorkerPool:
    def __init__(self, num_workers=None):
        # 1. Check if a specific count was passed (Manual override)
        # 2. Check an Environment Variable (CI/CD / Systemd override)
        # 3. Fall back to the OS core count (Dynamic default)
        env_workers = os.getenv("NEURALSENTRY_WORKERS")
        
        if num_workers is not None:
            self.num_workers = num_workers
        elif env_workers:
            self.num_workers = int(env_workers)
        else:
            # Oracle 4-core -> 3 workers
            # Local 8-core -> 7 workers
            self.num_workers = max(1, (os.cpu_count() or 1) - 1)
        
        self.processes = []
        
    def start(self):
        for i in range(self.num_workers):
            p = multiprocessing.Process(target=self.worker_loop, args=(i,))
            p.start()
            self.processes.append(p) # Store the process object