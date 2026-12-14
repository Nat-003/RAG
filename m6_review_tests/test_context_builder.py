"""M6 context selection tests; no model weights or network required."""
from copy import deepcopy
import random

import pytest
from pydantic import BaseModel, ValidationError
from src.generation.context import ContextBuilder
from src.models import Chunk, MinimalSource


class FakeTokenizer:
    """Count characters with a fixed chat overhead; record template calls."""
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((deepcopy(messages), kwargs.copy()))
        assert kwargs == dict(tokenize=True, add_generation_prompt=True,
                              enable_thinking=False, return_dict=False)
        assert [m['role'] for m in messages] == ['system', 'user']
        return [0] * self.count(messages)

    @staticmethod
    def count(messages):
        return 17 + sum(len(m['content']) for m in messages)


def chunk(cid, text):
    return Chunk(chunk_id=cid, text=text, source=MinimalSource(
        file_path=f'data/raw/{cid}.txt', first_character_index=7,
        last_character_index=7+len(text)))


def make_builder(question='What?', extra=0):
    tok = FakeTokenizer()
    base = ContextBuilder(tok).build(question, []).input_token_count
    tok.calls.clear()
    return ContextBuilder(tok, base+extra+1, 1), tok, base


@pytest.mark.parametrize('context,output', [(4096,0),(4096,-1),(4096,4096),
    (4096,5000),(32769,1),(0,1),(-10,-5)])
def test_invalid_budgets(context,output):
    with pytest.raises(ValueError):
        ContextBuilder(FakeTokenizer(), context, output)


@pytest.mark.parametrize('context,output', [(4096,384),(32768,1),(2,1)])
def test_valid_budgets(context,output):
    b = ContextBuilder(FakeTokenizer(),context,output)
    assert b.max_input_tokens == context-output


def test_defaults():
    t=FakeTokenizer(); b=ContextBuilder(t)
    assert b.tokenizer is t
    assert (b.max_context_tokens,b.max_output_tokens,b.max_input_tokens)==(4096,384,3712)


def test_empty_context():
    b,t,base=make_builder()
    p=b.build('What?',[])
    assert isinstance(p, BaseModel)
    assert p.selected_sources==[]
    assert p.input_token_count==base==t.count(p.messages)
    assert 'What?' in p.messages[1]['content']
    assert len(t.calls)==1


def test_base_exceeds_budget():
    b,t,base=make_builder()
    with pytest.raises(ValueError):
        b.build('What? longer', [chunk(1,'x')])
    assert len(t.calls)==1


def test_exact_fit():
    c=chunk(1,'x'); b,t,base=make_builder(extra=2)
    p=b.build('What?',[c]); assert p.selected_sources==[c.source]
    assert p.input_token_count==base+2==b.max_input_tokens


def test_one_over():
    c=chunk(1,'x'); b,t,base=make_builder(extra=1)
    p=b.build('What?',[c]); assert p.selected_sources==[]
    assert p.input_token_count==base


def test_all_fit_preserve_order_and_text():
    b,t,base=make_builder(extra=100)
    cs=[chunk(9,'abc'),chunk(2,'def'),chunk(7,'ghi')]
    p=b.build('What?',cs)
    assert p.selected_sources==[c.source for c in cs]
    assert p.messages[1]['content'].endswith('\nabc\ndef\nghi')
    assert p.input_token_count==t.count(p.messages)==base+12


def test_skip_then_accept():
    b,t,base=make_builder(extra=7)
    cs=[chunk(1,'abc'),chunk(2,'REJECTED'),chunk(3,'de')]
    p=b.build('What?',cs)
    assert p.selected_sources==[cs[0].source,cs[2].source]
    assert p.messages[1]['content'].endswith('\nabc\nde')
    assert 'REJECTED' not in p.messages[1]['content']
    assert p.input_token_count==base+7
    assert len(t.calls)==4
    assert 'REJECTED' not in t.calls[-1][0][1]['content']


def test_all_rejected():
    b,t,base=make_builder(extra=1)
    p=b.build('What?',[chunk(1,'abc'),chunk(2,'def')])
    assert p.selected_sources==[] and p.input_token_count==base
    assert len(t.calls)==3


def test_unicode_and_crlf():
    b,t,base=make_builder(extra=100)
    c=chunk(1,'café 🦊\r\n日本語')
    p=b.build('What?',[c]); assert p.selected_sources==[c.source]
    assert p.messages[1]['content'].endswith(c.text)
    assert p.input_token_count==t.count(p.messages)


def test_reuse_no_leakage():
    b,t,base=make_builder(extra=100)
    first=b.build('What?',[chunk(1,'FIRST')]); second=b.build('Next?',[chunk(2,'SECOND')])
    assert 'FIRST' not in second.messages[1]['content']
    assert 'SECOND' not in first.messages[1]['content']
    assert second.selected_sources[0].file_path.endswith('/2.txt')


def test_input_unchanged():
    b,t,base=make_builder(extra=100)
    cs=[chunk(1,'abc'),chunk(2,'def')]; prior=[c.model_dump() for c in cs]
    b.build('What?',cs)
    assert [c.model_dump() for c in cs]==prior


def test_output_reserved():
    t=FakeTokenizer(); b=ContextBuilder(t)
    cs=[chunk(i,'a'*1000+str(i)) for i in range(8)]
    p=b.build('What?',cs)
    assert p.input_token_count+384<=4096
    assert len(p.selected_sources)==3


@pytest.mark.parametrize('seed',range(5))
def test_random_greedy_reference(seed):
    rng=random.Random(seed)
    for _ in range(20):
        cap=rng.randint(0,200); b,t,base=make_builder(extra=cap)
        cs=[chunk(i,chr(65+i)*rng.randint(1,100)) for i in range(15)]
        expected=[]; used=0
        for c in cs:
            cost=len(c.text)+1
            if used+cost<=cap:
                expected.append(c); used+=cost
        p=b.build('What?',cs)
        assert p.selected_sources==[c.source for c in expected]
        assert p.input_token_count==base+used
        assert p.input_token_count<=b.max_input_tokens
        assert len(t.calls)==len(cs)+1


def test_package_roundtrip_and_validation():
    b,t,base=make_builder(extra=5); p=b.build('What?',[chunk(1,'abc')])
    cls=type(p); assert cls.model_validate_json(p.model_dump_json())==p
    for changes in [{'messages':[]},{'input_token_count':0},{'input_token_count':-1},
                    {'selected_sources':[{'file_path':'x','first_character_index':5,'last_character_index':1}]}]:
        data=p.model_dump();data.update(changes)
        with pytest.raises(ValidationError): cls.model_validate(data)
