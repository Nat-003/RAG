"""Optional integration tests with the cached, real Qwen tokenizer.

No network access or model weights are required. Run after fixing the
ContextBuilder import. These tests are skipped if Transformers or the
cached tokenizer are unavailable.
"""
import pytest

transformers = pytest.importorskip('transformers')
from src.generation.context import ContextBuilder
from src.models import Chunk, MinimalSource


@pytest.fixture(scope='module')
def tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained(
            'Qwen/Qwen3-0.6B', local_files_only=True)
    except OSError as exc:
        pytest.skip(f'Cached Qwen tokenizer unavailable: {exc}')


def chunk(cid, text):
    return Chunk(chunk_id=cid, text=text, source=MinimalSource(
        file_path=f'data/raw/{cid}.txt', first_character_index=0,
        last_character_index=len(text)))


def count(tokenizer, package):
    return len(tokenizer.apply_chat_template(
        package.messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=False))


def test_exact_chat_count(tokenizer):
    b = ContextBuilder(tokenizer)
    cs = [chunk(1, 'def cache():\n    return "mémoire 🦊"'),
          chunk(2, 'The GPU cache stores key and value tensors.')]
    p = b.build('How does the cache work?', cs)
    assert p.selected_sources == [c.source for c in cs]
    assert p.input_token_count == count(tokenizer, p)
    assert p.input_token_count + b.max_output_tokens <= b.max_context_tokens
    assert all(c.text in p.messages[1]['content'] for c in cs)


def test_real_tokenizer_exact_budget(tokenizer):
    c = chunk(1, 'The server listens on port 8361.')
    question = 'Which port?'
    full = ContextBuilder(tokenizer).build(question, [c])
    n = count(tokenizer, full)
    assert full.selected_sources == [c.source]
    exact = ContextBuilder(tokenizer, n+16, 16).build(question, [c])
    assert exact.selected_sources == [c.source]
    assert exact.input_token_count == n
    limited = ContextBuilder(tokenizer, n+15, 16).build(question, [c])
    assert limited.selected_sources == []
    assert limited.input_token_count == count(tokenizer, limited)


def test_real_tokenizer_skip_and_continue(tokenizer):
    a, b, c = chunk(1, 'GPU cache.'), chunk(2, 'REJECTED ' * 160), chunk(3, 'Stores tensors.')
    question = 'What does the cache store?'
    limit = count(tokenizer, ContextBuilder(tokenizer).build(question, [a, c]))
    p = ContextBuilder(tokenizer, limit+32, 32).build(question, [a, b, c])
    assert p.selected_sources == [a.source, c.source]
    assert 'REJECTED' not in p.messages[1]['content']
    assert p.input_token_count == count(tokenizer, p) <= limit
