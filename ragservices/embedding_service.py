import gc
import os

import torch
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode, SparseEmbeddings, SparseVector
from qdrant_client import QdrantClient, models
from ragservices import qdrant_hybrid_service as QH
from utils import get_logger,config

logger = get_logger(__name__)
global_variable = config.get_settings()
class OOMSafeEmbeddings(Embeddings):
    """Wraps an embedding model. On CUDA out-of-memory it halves the batch size
    and retries the same batch, so a build keeps going instead of failing."""

    def __init__(self, base, batch_size=16):
        self.base = base
        self.batch_size = batch_size

    def embed_documents(self, texts):
        out, i = [], 0
        while i < len(texts):
            batch = texts[i:i + self.batch_size]
            try:
                out.extend(self.base.embed_documents(batch))
                i += len(batch)
            except torch.cuda.OutOfMemoryError:
                EmbedingService.clear_cuda()
                if self.batch_size == 1:
                    raise
                self.batch_size = max(1, self.batch_size // 2)
                print(f"  CUDA OOM -> retrying with batch size {self.batch_size}")
        return out

    def embed_query(self, text):
        return self.base.embed_query(text)


# NEW ----------------------------------------------------------------------------------
class BM25SparseEmbeddings(SparseEmbeddings):
    """Keyword side of the hybrid db. Same tokenizer and weights as qdrant_hybrid_service.py, so a db built here is
    identical to one made by `qdrant_hybrid_service.py convert`.
    avgdl = average chunk length in words; it is measured over ALL chunks of the PDF being added."""

    def __init__(self, avgdl: float = 100.0):
        self.avgdl = avgdl

    @staticmethod
    def _to_lc(sv):
        return SparseVector(indices=list(sv.indices), values=list(sv.values))

    def embed_documents(self, texts):
        return [self._to_lc(QH.encode_doc(t, self.avgdl)) for t in texts]

    def embed_query(self, text):
        sv = QH.encode_query(text) or models.SparseVector(indices=[], values=[])
        return self._to_lc(sv)
## Converts chunks to embeddings and stores them in the vector db (Qdrant, local mode).
## One db folder can hold many PDFs: every chunk carries metadata["source"].
class EmbedingService:
    # Local Qdrant allows ONE open client per folder, so clients are cached
    # here and reused for every PDF that goes into the same db.
    _clients = {}

    def __init__(self):
        self.client = QdrantClient(
            url=global_variable.QDRANT_URL,
            timeout=60,
        )

    @staticmethod
    def clear_cuda():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ model
    def embed(self, model_name, device=None, batch_size=16, max_seq_length=512):
        # falls back to CPU automatically if CUDA is not available
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Embedding device: {device}")

        model_kwargs = {"device": device}
        if device.startswith("cuda"):
            # fp16 halves the weight memory (BGE-M3: ~2.2 GB -> ~1.1 GB)
            model_kwargs["model_kwargs"] = {"torch_dtype": torch.float16}

        base = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs={
                "batch_size": batch_size,
                "normalize_embeddings": True,
            },
        )
        # BGE-M3 defaults to 8192 tokens, which is what caused the CUDA OOM
        base._client.max_seq_length = max_seq_length

        return OOMSafeEmbeddings(base, batch_size=batch_size)

    # ---------------------------------------------------------------- Qdrant
    def get_client(self, db_path):
        if db_path not in EmbedingService._clients:
            os.makedirs(db_path, exist_ok=True)
            EmbedingService._clients[db_path] = QdrantClient(path=db_path)
        return EmbedingService._clients[db_path]

    @staticmethod
    def _source_filter(source):
        return models.Filter(must=[
            models.FieldCondition(key="metadata.source",
                                  match=models.MatchValue(value=source))
        ])

    def count_source(self, db_path, collection_name, source):
        """How many vectors of ONE pdf are in the collection."""
        if not self.client.collection_exists(collection_name):
            return 0
        return self.client.count(
            collection_name=collection_name,
            count_filter=self._source_filter(source),
            exact=True,
        ).count

    def delete_source(self, db_path, collection_name, source):
        """Remove only ONE pdf's vectors; other PDFs stay untouched."""
        if not self.client.collection_exists(collection_name):
            return
        self.client.delete(
            collection_name=collection_name,
            points_selector=models.FilterSelector(filter=self._source_filter(source)),
        )

    # NEW
    @staticmethod
    def _is_hybrid(client, collection_name):
        """True if the collection already has the 'bm25' sparse vector."""
        info = client.get_collection(collection_name)
        return global_variable.SPARSE in (info.config.params.sparse_vectors or {})

    # NEW
    @staticmethod
    def _dense_vector_name(client, collection_name):
        """'' for an old unnamed vector, otherwise the name of the dense vector."""
        vecs = client.get_collection(collection_name).config.params.vectors
        return next(iter(vecs)) if isinstance(vecs, dict) else ""
    #adds chunks in LangChain HYBRID mode, using BM25SparseEmbeddings for the keyword side
    '''def vectore_store(self, embeddings, langchain_chunks, collection_name, db_path,
                      source=None, batch=256,hybrid=True):
        """Adds chunks to the collection (creates it if missing).
        If `source` is given, that PDF's old vectors are removed first, so a
        rerun never creates duplicates and other PDFs are never touched."""
        logger.info(f"Initializing vector store for {collection_name}")
        client = self.get_client(db_path)
        logger.info(f"Initializing client for {collection_name}")
        if not client.collection_exists(collection_name):
            size = len(embeddings.embed_query("dimension probe"))
            if hybrid:  # CHANGED: named dense vector + sparse BM25 vector, created BEFORE any chunk is inserted
                self.create_hybrid_collection(client, collection_name, size, models.Distance.COSINE)
            else:
                client.create_collection(
                    collection_name=collection_name,
                    vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
                )

        if source is not None:
            self.delete_source(db_path, collection_name, source)

        if self._is_hybrid(client, collection_name):
            avgdl = (sum(len(QH.tokenize(d.page_content)) for d in langchain_chunks)
                     / max(len(langchain_chunks), 1)) or 1.0
            vector_store = QdrantVectorStore(
                client=client,
                collection_name=collection_name,
                embedding=embeddings,
                sparse_embedding=BM25SparseEmbeddings(avgdl=avgdl),
                retrieval_mode=RetrievalMode.HYBRID,
                vector_name=global_variable.DENSE,
                sparse_vector_name=global_variable.SPARSE,
            )

        for i in range(0, len(langchain_chunks), batch):
            vector_store.add_documents(langchain_chunks[i:i + batch])

        return vector_store'''

    def _ensure_collection(self, collection_name, embeddings):
        if self.client.collection_exists(collection_name):
            return
        dim = len(embeddings.embed_query("dimension probe"))
        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        self.client.create_payload_index(
            collection_name=collection_name,
            field_name="metadata.source",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    def vectore_store(self, embeddings, langchain_chunks, collection_name,
                      source, db_path=None):
        self._ensure_collection(collection_name, embeddings)
        self.delete_source(db_path,collection_name, source)  # remove old vectors of this PDF
        vs = QdrantVectorStore(
            client=self.client,
            collection_name=collection_name,
            embedding=embeddings,
        )
        vs.add_documents(langchain_chunks, batch_size=64)
        return vs
    def create_hybrid_collection(self,client: QdrantClient, name: str, dense_size: int,
                                 distance: models.Distance = models.Distance.COSINE) -> None:
        """The configuration that must exist BEFORE the chunks are inserted."""
        client.create_collection(
            collection_name=name,
            vectors_config={global_variable.DENSE: models.VectorParams(size=dense_size, distance=distance)},
            sparse_vectors_config={global_variable.SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
    #detects the collection type: hybrid db -> HYBRID store, old dense-only db -> DENSE store
    def open_store(self, embeddings, collection_name, db_path):
        """Open an existing db for searching (no building).
        Hybrid db -> dense + BM25 fused with RRF.  Old db -> dense only."""
        client = self.get_client(db_path)
        if self._is_hybrid(client, collection_name):  # CHANGED
            return QdrantVectorStore(
                client=client,
                collection_name=collection_name,
                embedding=embeddings,
                sparse_embedding=BM25SparseEmbeddings(),  # queries do not need avgdl
                retrieval_mode=RetrievalMode.HYBRID,
                vector_name=global_variable.DENSE,
                sparse_vector_name=global_variable.SPARSE,
            )
        return QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding=embeddings,
            vector_name=self._dense_vector_name(client, collection_name),
        )