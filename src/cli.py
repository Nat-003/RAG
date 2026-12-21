from pathlib import Path
from src.models import MinimalSource, UnansweredQuestion, MinimalSearchResults, StudentSearchResults, RagDataset, Chunk, RetrievedChunk
from src.indexing.indexer import Indexer
from src.storage.index_store import IndexStorage
from src.retrieval.retriever import Retriever
from src.dataset_io import save_json, load_json
from src.evaluation import Evaluator
from src.generation.source_resolver import SourceResolver
from tqdm import tqdm
import sys

def index(
    corpus_path: str = "data/raw",
    storage_path: str = "data/processed",
    max_chunk_size: int = 2000,
) -> None:
    """Build and persist the corpus index."""
    if not 1 <= max_chunk_size <= 2000:
        raise ValueError("Invalid chunk size")
    root = Path.cwd()
    corpus_file_path = Path(corpus_path)
    storage_file_path = Path(storage_path)
    indexer = Indexer(root, corpus_file_path, max_chunk_size)
    bm25 = indexer.build()
    if indexer.failed_read:
        print(f"Read issues: {len(indexer.failed_read)}", file=sys.stderr)
        for path, reason in indexer.failed_read.items():
            print(f"  {path}: {reason}", file=sys.stderr)
    index_storage = IndexStorage(storage_file_path)
    index_storage.save(bm25, max_chunk_size)
    print(f"Indexed {bm25.total_documents} chunks")
    print(f"Index saved to {storage_file_path}")

def search(
    query: str,
    k: int = 5,
    output_path: str = "data/output/search_results/single_query.json",
    storage_path: str = "data/processed",
) -> None:
    """Retrieve the top-k sources for a given query."""
    if query.strip() == "":
        raise ValueError('Empty query')
    if k < 0:
        raise ValueError("Invalide K")
    index_storage = IndexStorage(Path(storage_path))
    bm25 = index_storage.load()
    retriever = Retriever(bm25)
    search_result = retriever.search(query, k)
    sources: list[MinimalSource] = [
        res.chunk.source for res in search_result
    ]
    question = UnansweredQuestion(question=query)
    result = MinimalSearchResults(
        question_id=question.question_id,
        question=question.question,
        retrieved_sources=sources,
    )
    student_search_results = StudentSearchResults(search_results=[result], k = k)
    save_json(output_path, student_search_results)
    print(f"Search save at {output_path}")

def search_dataset(dataset_path: str, k: int, save_directory: str, storage_path: str = "data/processed") -> None:
    if k < 0:
        raise ValueError("Invalide K")
    dataset = load_json(dataset_path, RagDataset)
    index_storage = IndexStorage(Path(storage_path))
    bm25 = index_storage.load()
    retriever = Retriever(bm25)
    search_results: list[MinimalSearchResults] = []
    for q in tqdm(dataset.rag_questions,  desc="Searching questions", unit="question"):
        retrieved_chunks = retriever.search(q.question, k)
        sources: list[MinimalSource] = [
                res.chunk.source for res in retrieved_chunks
            ]
        minimal_search_result = MinimalSearchResults(question_id=q.question_id, question=q.question, retrieved_sources=sources)
        search_results.append(minimal_search_result)
    student_search_results = StudentSearchResults(search_results=search_results, k = k)
    save_to = Path(save_directory) / Path(dataset_path).name
    save_json(save_to, student_search_results)

def answer(
    query: str,
    output_path: str = "data/output/search_results_and_answer/single_query.json",
    storage_path: str = "data/processed",
    k: int = 5,
) -> None:
    """Generate a grounded answer using retrieved source chunks."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from src.generation.context import ContextBuilder
    from src.generation.generator import Generator
    from src.models import MinimalAnswer, StudentSearchResultsAndAnswer
    if query.strip() == "":
        raise ValueError("Empty query")
    if k < 0:
        raise ValueError("Invalid k")
    index_storage = IndexStorage(Path(storage_path))
    bm25 = index_storage.load()
    retriever = Retriever(bm25)
    retrieved_chunks: list[RetrievedChunk] = retriever.search(query, k)
    chunk_list: list[Chunk] = []
    for res in retrieved_chunks:
        chunk_list.append(res.chunk)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")
    context_builder = ContextBuilder(tokenizer)
    package = context_builder.build(query, chunk_list)
    generator = Generator(tokenizer, model)
    generated_answer = generator.generate(package)
    question = UnansweredQuestion(question=query)
    result = MinimalAnswer(
        question_id=question.question_id,
        question=question.question,
        retrieved_sources=[chunk.source for chunk in chunk_list],
        answer=generated_answer,
    )
    student_result = StudentSearchResultsAndAnswer(
        search_results=[result],
        k=k,
    )
    save_json(output_path, student_result)
    print(generated_answer)
    print(f"Answer saved to {output_path}")

def answer_dataset(
    student_search_results_path: str,
    save_directory: str,
    storage_path: str = "data/processed",
) -> None:
    """Generate answers for previously retrieved dataset sources."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from src.generation.context import ContextBuilder
    from src.generation.generator import Generator
    from src.generation.source_resolver import SourceResolver
    from src.models import MinimalAnswer, StudentSearchResultsAndAnswer
    dataset = load_json(student_search_results_path, StudentSearchResults)
    index_storage = IndexStorage(Path(storage_path))
    bm25 = index_storage.load()
    source_resolver = SourceResolver(bm25.chunks)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")
    context_builder = ContextBuilder(tokenizer)
    generator = Generator(tokenizer, model)
    answers: list[MinimalAnswer] = []
    for res in tqdm(dataset.search_results, desc="Generating answers", unit="question"):
        chunks = [source_resolver.resolve(source) for source in res.retrieved_sources]
        package = context_builder.build(res.question, chunks)
        generated_answer = generator.generate(package)
        result = MinimalAnswer(
            question_id=res.question_id,
            question=res.question,
            retrieved_sources=res.retrieved_sources,
            answer=generated_answer,
        )
        answers.append(result)
    student_result = StudentSearchResultsAndAnswer(search_results=answers, k=dataset.k)
    save_to = Path(save_directory) / Path(student_search_results_path).name
    save_json(save_to, student_result)
    print(f"Answers saved to {save_to}")


def evaluate(student_search_results_path: str, dataset_path: str) -> None:
    dataset = load_json(dataset_path, RagDataset)
    student_search_result = load_json(student_search_results_path, StudentSearchResults)
    evaluator = Evaluator(dataset, student_search_result)
    stud_k = student_search_result.k
    depth = set([1, 3, 5, 10, stud_k])
    sorted_depth = sorted(depth)
    for k in sorted_depth:
        if k > stud_k:
            break
        print(f"Recall@{k}: {evaluator.calculate_dataset_recall_at_k(k):.3f}")
