import itertools
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

DOCS = [  # edit these to whatever you want to ask about
    Document(page_content="Employees get 24 days of paid leave per year. Unused days carry over.",
             metadata={"chunk_id": "k1", "doc_id": "d1", "title": "Leave policy", "page": 1}),
    Document(page_content="The office is closed on public holidays. Remote work needs manager approval.",
             metadata={"chunk_id": "k2", "doc_id": "d2", "title": "Office rules", "page": 3}),
]

class FakeRepo:                                   # in-memory, replaces Postgres
    def __init__(self): self.chats, self.messages = {}, []
    async def get_history(self, chat_id, tenant_id, user_id, turns=3):
        return self.chats.setdefault(chat_id, [])[-turns * 2:]      # any chat id is accepted
    async def get_usage_today(self, tenant_id):
        return (len([m for m in self.messages if m["tenant_id"] == tenant_id]), 0)
    async def save_exchange(self, **kw):
        self.messages.append(kw)
        h = self.chats.setdefault(kw["chat_id"], [])
        h += [{"role": "user", "content": kw["question"]}, {"role": "assistant", "content": kw["answer"]}]

class FakeRetriever:                              # replaces Qdrant: keyword overlap
    async def search(self, query, qvec, principal):
        words = set(query.lower().split())
        hits = [Document(page_content=d.page_content, metadata={**d.metadata, "vec": 0.9, "bm25": 5.0})
                for d in DOCS if words & set(d.page_content.lower().split())]
        return hits                                # no overlap -> [] -> "could not find this" path
    def is_relevant(self, docs): return bool(docs)

class FakeReranker:
    async def rerank(self, query, docs): return docs[:6], True

class FakeEmbeddings:
    async def aembed_query(self, text): return [1.0, 0.0, 0.0, 0.0]

class NullCache:
    async def ensure_index(self): return True
    async def get(self, *a): return None
    async def put(self, *a): pass

def fake_llm(answers=None):                        # replaces the API; answers must cite [c1] to pass the output guard
    return GenericFakeChatModel(messages=itertools.cycle(
        [AIMessage(content=a) for a in (answers or ["Employees get 24 days of paid leave per year [c1]."])]))