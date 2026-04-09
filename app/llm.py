from langchain_core.language_models.llms import LLM
from pydantic import PrivateAttr
from google import genai


class GemmaLLM(LLM):
    _client: genai.Client = PrivateAttr()
    _model_name: str = PrivateAttr()

    def __init__(self, api_key: str, model: str = "gemini-flash-latest"):
        super().__init__()
        self._client = genai.Client(api_key=api_key)
        self._model_name = model

    def _call(self, prompt: str, stop=None) -> str:
        response = self._client.models.generate_content(
            model=self._model_name, contents=prompt
        )
        return response.text

    @property
    def _llm_type(self) -> str:
        return "gemma"


def get_llm():
    llm = GemmaLLM(api_key="AIzaSyDoRjEFq-KeC3IASJQvsH_zgqI-nhcO3J8")
    return llm


if __name__ == "__main__":
    llm = get_llm()
    print(llm.invoke("How are you?"))
