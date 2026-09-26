import itertools
import json
import os
import time
from pathlib import Path

from langchain_core.language_models.llms import LLM
from langchain_core.outputs import GenerationChunk
from pydantic import PrivateAttr
from google import genai
from google.genai import errors

KEY_FILE = Path(__file__).parent / "key.json"
FALLBACK_MODELS = ["gemini-flash-lite-latest"]
RETRYABLE_CODES = (429, 500, 503)


def load_api_key():
    """Read the Gemini API key from GEMINI_API_KEY, falling back to app/key.json."""
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key

    if KEY_FILE.exists():
        with open(KEY_FILE, "rb") as f:
            return json.load(f)["key"]

    raise RuntimeError(
        "Gemini API key not found. Set the GEMINI_API_KEY environment variable "
        'or create app/key.json containing {"key": "<your-key>"}.'
    )


class GemmaLLM(LLM):
    _client: genai.Client = PrivateAttr()
    _model_name: str = PrivateAttr()

    def __init__(self, api_key: str, model: str = "gemini-flash-latest"):
        super().__init__()
        self._client = genai.Client(api_key=api_key)
        self._model_name = model

    def _models(self):
        return [self._model_name] + [m for m in FALLBACK_MODELS if m != self._model_name]

    def _with_retry(self, request):
        # Gemini regularly returns 503/429 under load, so retry with backoff,
        # then fall back to a lighter model before giving up.
        last_error = None

        for model in self._models():
            for attempt in range(3):
                try:
                    return request(model)
                except (errors.ServerError, errors.ClientError) as e:
                    if e.code not in RETRYABLE_CODES:
                        raise
                    last_error = e
                    time.sleep(2**attempt)

        raise last_error

    def _call(self, prompt: str, stop=None, run_manager=None, **kwargs) -> str:
        response = self._with_retry(
            lambda model: self._client.models.generate_content(model=model, contents=prompt)
        )
        return response.text

    def _stream(self, prompt: str, stop=None, run_manager=None, **kwargs):
        def start_stream(model):
            # Pull the first chunk inside the retry, since that's when overload errors surface.
            stream = self._client.models.generate_content_stream(model=model, contents=prompt)
            first = next(stream, None)
            return first, stream

        first, stream = self._with_retry(start_stream)
        for chunk in itertools.chain([first] if first else [], stream):
            if chunk.text:
                if run_manager:
                    run_manager.on_llm_new_token(chunk.text)
                yield GenerationChunk(text=chunk.text)

    @property
    def _llm_type(self) -> str:
        return "gemma"


def get_llm():
    llm = GemmaLLM(api_key=load_api_key())
    return llm


if __name__ == "__main__":
    llm = get_llm()
    print(llm.invoke("How are you?"))
