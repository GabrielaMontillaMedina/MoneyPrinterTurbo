from unittest.mock import Mock

from pydub import AudioSegment
import pytest
import requests

from app.services import voice



@pytest.fixture
def accepted_audio():
    response = requests.Response()
    response.status_code = 200
    with AudioSegment.silent(duration=200).export(format='mp3') as encoded:
        response._content = encoded.read()
    return response


