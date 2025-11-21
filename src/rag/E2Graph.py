from src.architecture.RAG import RAG
from src.models import RagQuestion, RagAnswer, RagDataset, RagDatasetAnswers


class E2Graph(RAG):
    name: str = "E2Graph"
    version: str = "1.0.0"

    def __init__(self, k: int = 5):
        self.k = k

    def create_index(self) -> None:
        pass

    def create_index_from_filename(self, filename: str) -> None:
        pass

    def create_index_from_directory(self, directory_name: str) -> None:
        pass

    def create_index_from_dataset(self, dataset_name: str) -> None:
        pass

    def retrieve(self, question: RagQuestion) -> RagAnswer:
        pass

    def retrieve_dataset(self, dataset: RagDataset) -> RagDatasetAnswers:
        pass
