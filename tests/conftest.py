import sys
from pathlib import Path
import pytest
from asgi_lifespan import LifespanManager

# Add root to path so 'main' is found
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from main import app as fastapi_app

@pytest.fixture
async def initialized_app():
    # Trigger startup events
    async with LifespanManager(fastapi_app):
        # Yield the actual FastAPI object so tests can access .state
        yield fastapi_app