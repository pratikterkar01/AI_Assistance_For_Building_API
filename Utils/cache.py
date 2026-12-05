"""Semantic cache on Redis Stack (RediSearch vector index). Key scope = tenant + ACL fingerprint + corpus version."""
from __future__ import annotations
import hashlib, json, uuid
from dataclasses import dataclass

import numpy as np
from redis.asyncio import Redis
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.index_definition  import IndexDefinition, IndexType
from redis.commands.search.query import Query

from utils import get_settings

INDEX = "idx:semcache"
PREFIX = "semcache:"

Settings = get_settings()
def _tag(x: str) -> str:
    return hashlib.sha1(x.encode()).hexdigest()[:16]


def scope_key(tenant_id: str, acl_principals: list[str], corpus_version: str = "v1") -> tuple[str, str]:
    """Two users with different document ACLs must NOT share cached answers."""
    acl_fp = hashlib.sha1("|".join(sorted(acl_principals)).encode()).hexdigest()[:16]
    return _tag(tenant_id), _tag(f"{acl_fp}:{corpus_version}")


@dataclass
class CachedAnswer:
    answer: str
    citations: list[dict]


class SemanticCache:
    def __init__(self, r: Redis, s: Settings):
        """`r` must be created with decode_responses=False (vectors are bytes)."""
        self.r, self.s = r, s

    async def ensure_index(self) -> None:
        try:
            await self.r.ft(INDEX).info()
        except Exception:
            await self.r.ft(INDEX).create_index(
                [TagField("tenant"), TagField("scope"),
                 VectorField("vec", "HNSW", {"TYPE": "FLOAT32", "DIM": self.s.embed_dim,
                                             "DISTANCE_METRIC": "COSINE"})],
                definition=IndexDefinition(prefix=[PREFIX], index_type=IndexType.HASH))

    async def get(self, tenant: str, scope: str, vec: np.ndarray) -> CachedAnswer | None:
        q = (Query(f"(@tenant:{{{tenant}}} @scope:{{{scope}}})=>[KNN 1 @vec $v AS dist]")
             .return_fields("answer", "citations", "dist").sort_by("dist").paging(0, 1).dialect(2))
        res = await self.r.ft(INDEX).search(q, query_params={"v": vec.astype(np.float32).tobytes()})
        if not res.docs:
            return None
        d = res.docs[0]
        if float(d.dist) > 1.0 - self.s.cache_similarity:
            return None
        return CachedAnswer(d.answer if isinstance(d.answer, str) else d.answer.decode(),
                            json.loads(d.citations))

    async def put(self, tenant: str, scope: str, vec: np.ndarray, answer: str, citations: list[dict]) -> None:
        key = f"{PREFIX}{tenant}:{uuid.uuid4().hex}"
        await self.r.hset(key, mapping={"tenant": tenant, "scope": scope, "answer": answer,
                                        "citations": json.dumps(citations),
                                        "vec": vec.astype(np.float32).tobytes()})
        await self.r.expire(key, self.s.cache_ttl_s)
