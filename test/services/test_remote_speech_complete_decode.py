import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest
import requests
from moviepy.audio.io.AudioFileClip import AudioFileClip

from app.config import config
from app.services import voice




