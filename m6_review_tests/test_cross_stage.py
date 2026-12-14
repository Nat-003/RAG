"""Additional synthetic checks for unchanged M1/M4/M5 contracts."""
from pathlib import Path
import pytest
from pydantic import ValidationError
from src import cli
from src.models import (MinimalSource, Chunk, UnansweredQuestion, AnsweredQuestion,
                        RagDataset, MinimalSearchResults, StudentSearchResults,
                        MinimalAnswer, StudentSearchResultsAndAnswer)
from src.dataset_io import save_json, load_json
from src.generation.source_resolver import SourceResolver
from src.storage.index_store import IndexStorage
from src.retrieval.retriever import Retriever
from src.retrieval.bm25 import BM25
from src.evaluation import Evaluator


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw=Path('data/raw'); raw.mkdir(parents=True)
    (raw/'guide.md').write_text('gpu cache memory\n\nload tensor blocks',encoding='utf-8')
    (raw/'other.py').write_text('def example():\n    return 42\n',encoding='utf-8')
    cli.index(); return IndexStorage(Path('data/processed'))


def test_uuid_unique():
    assert UnansweredQuestion(question='q').question_id != UnansweredQuestion(question='q').question_id


def test_tuned_default(indexed):
    assert indexed.load_manifest().b==.25
    assert indexed.load().k1==1.5


def test_search_single(indexed):
    cli.search('gpu',k=5)
    result=load_json('data/output/search_results/single_query.json',StudentSearchResults)
    assert result.k==5 and len(result.search_results)==1
    assert result.search_results[0].retrieved_sources==[r.chunk.source for r in Retriever(indexed.load()).search('gpu',5)]


def test_search_batch_resolve_recall(indexed):
    questions=[UnansweredQuestion(question_id='a',question='gpu'),UnansweredQuestion(question_id='b',question='example')]
    path=Path('questions.json'); save_json(path,RagDataset(rag_questions=questions))
    cli.search_dataset(str(path),5,'results')
    result=load_json('results/questions.json',StudentSearchResults)
    assert result.k==5
    assert [(r.question_id,r.question) for r in result.search_results]==[(q.question_id,q.question) for q in questions]
    for r in result.search_results:
        assert len(r.retrieved_sources)==1
    (indexed.storage_path/'bm25_index.json').unlink(); (indexed.storage_path/'manifest.json').unlink()
    resolver=SourceResolver(indexed.load_chunks())
    for r in result.search_results:
        for source in r.retrieved_sources:
            c=resolver.resolve(source)
            original=Path(source.file_path).read_text(encoding='utf-8')
            assert c.text==original[source.first_character_index:source.last_character_index]
    gt=RagDataset(rag_questions=[AnsweredQuestion(question_id=r.question_id,question=r.question,sources=r.retrieved_sources,answer='reference') for r in result.search_results])
    evaluator=Evaluator(gt,result); assert evaluator.calculate_dataset_recall_at_k(1)==1 and evaluator.calculate_dataset_recall_at_k(0)==0
    save_json('reference.json',gt);cli.evaluate('results/questions.json','reference.json')


@pytest.mark.parametrize('k',[0,1,100])
def test_retriever_ranked(indexed,k):
    bm25=indexed.load();r=Retriever(bm25).search('gpu example',k)
    assert [(x.chunk.chunk_id,x.score) for x in r]==bm25.search('gpu example',k)


def test_resolver_missing(indexed):
    r=SourceResolver(indexed.load_chunks())
    with pytest.raises(ValueError): r.resolve(MinimalSource(file_path='missing',first_character_index=0,last_character_index=2))


def test_answer_schema(tmp_path):
    a=MinimalAnswer(question_id='a',question='q',retrieved_sources=[],answer='Insufficient evidence.')
    p=StudentSearchResultsAndAnswer(search_results=[a],k=5)
    save_json(tmp_path/'answer.json',p)
    assert load_json(tmp_path/'answer.json',StudentSearchResultsAndAnswer)==p


@pytest.mark.parametrize('span',[(0,1),(3,3),(4,2),(-1,5)])
def test_source_span(span):
    if span==(0,1):
        assert MinimalSource(file_path='x',first_character_index=span[0],last_character_index=span[1]).last_character_index==1
    else:
        with pytest.raises(ValidationError): MinimalSource(file_path='x',first_character_index=span[0],last_character_index=span[1])


def test_bad_json(tmp_path):
    p=tmp_path/'bad.json';p.write_text('{');
    with pytest.raises(ValueError):load_json(p,RagDataset)


def test_iou_boundaries():
    a=MinimalSource(file_path='a',first_character_index=0,last_character_index=100)
    for start,end,path,expected in [(95,100,'a',.05),(96,100,'a',.04),(100,150,'a',0),(0,100,'b',0),(0,100,'a',1)]:
        b=MinimalSource(file_path=path,first_character_index=start,last_character_index=end)
        assert Evaluator._calculate_iou(a,b)==pytest.approx(expected)
