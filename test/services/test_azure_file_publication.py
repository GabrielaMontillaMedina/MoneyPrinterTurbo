import shutil
import subprocess
import sys
import weakref
from datetime import timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from app.config import config
from app.services import voice




