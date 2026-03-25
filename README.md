# NeuralSentry AI Security Server

NeuralSentry is a high-performance, multi-process FastAPI server designed to detect prompt injection attacks in real-time. It utilizes **Shared Memory (SHM)** and **ONNX Runtime** to achieve sub-millisecond data transfer and high-speed CPU-bound inference.

## 🚀 Key Features

* **Zero-Copy Architecture**: Uses Linux `/dev/shm` to pass data between the API and worker processes, bypassing Python's GIL and serialization overhead.
* **Parallel Inference Pool**: A dedicated pool of workers running DeBERTa-v3-base fine-tuned for injection detection.
* **Hybrid Protection**: Combines a fast keyword-based engine with semantic AI analysis.
* **Production Grade**: Integrated rate-limiting (SlowAPI), structured JSON logging, and systemd service compatibility.

## 🛠 Tech Stack

* **Language**: Python 3.12+ (managed via `uv`)
* **Framework**: FastAPI / Uvicorn
* **AI Engine**: ONNX Runtime (CPU)
* **Memory**: POSIX Shared Memory (`/dev/shm`)
* **OS**: Fedora / Linux

## 📦 Installation

1. **Clone the repository**:
   ```bash
   git clone [https://github.com/your-username/neural_sentry_server.git](https://github.com/your-username/neural_sentry_server.git)
   cd neural_sentry_server