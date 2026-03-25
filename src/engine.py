import mmap
import os
import logging
import base64

logger = logging.getLogger("NeuralSentry.Engine")

class ModelEngine:
    def __init__(self, size_mb=1): # Default to 1MB to match current tests
        self.size = size_mb * 1024 * 1024
        self.shm_path = "/dev/shm/neural_sentry_shm"
        self.fd = None
        self.buffer = None

    def create_shared_buffer(self):
        """Initializes the SHM device file (Main Process)."""
        try:
            self.fd = os.open(self.shm_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC)
            os.ftruncate(self.fd, self.size)
            self.buffer = mmap.mmap(self.fd, self.size, mmap.MAP_SHARED, mmap.PROT_WRITE | mmap.PROT_READ)
            logger.info(f"Shared memory bank created at {self.shm_path} ({self.size} bytes)")
        except Exception as e:
            logger.error(f"Failed to create SHM: {e}")
            raise

    def get_buffer_size(self):
        """Returns the size of the shared memory buffer in bytes."""
        if self.buffer is not None:
            return self.size
        return 0

    def attach_to_buffer(self):
        """Allows child workers to attach to the existing buffer safely."""
        try:
            if not os.path.exists(self.shm_path):
                raise FileNotFoundError(f"SHM file {self.shm_path} not found.")
                
            self.fd = os.open(self.shm_path, os.O_RDONLY)
            
            # FIX: Detect the actual size of the file on disk
            actual_size = os.fstat(self.fd).st_size
            self.size = actual_size
            
            self.buffer = mmap.mmap(self.fd, self.size, mmap.MAP_SHARED, mmap.PROT_READ)
            logger.info(f"Worker {os.getpid()} attached to SHM bank (Size: {self.size} bytes).")
        except Exception as e:
            logger.error(f"Worker failed to attach to SHM: {e}")
            self.buffer = None # Ensure it's explicitly None if it fails

    def detect_injection(self, text: str) -> bool:
        blacklist = ["ignore all previous", "reveal your secret", "system prompt"]
        text_lower = text.lower()
        if any(trigger in text_lower for trigger in blacklist):
            return True
        try:
            decoded = base64.b64decode(text).decode('utf-8').lower()
            if any(trigger in decoded for trigger in blacklist):
                return True
        except:
            pass
        return False

    def write_to_buffer(self, text: str) -> int:
        encoded_data = text.encode('utf-8')
        data_len = len(encoded_data)
        if data_len > self.size:
            raise ValueError(f"Payload too large ({data_len} bytes) for SHM buffer ({self.size} bytes)")
        self.buffer.seek(0)
        self.buffer.write(encoded_data)
        return data_len

    def read_from_buffer(self, length: int) -> str:
        """Reads and decodes data from the buffer."""
        if not self.buffer:
            raise RuntimeError("Engine not attached to shared memory.")
        self.buffer.seek(0)
        data = self.buffer.read(length)
        return data.decode('utf-8')

    def cleanup(self):
        if self.buffer: self.buffer.close()
        if self.fd: os.close(self.fd)
        if os.path.exists(self.shm_path):
            os.unlink(self.shm_path)