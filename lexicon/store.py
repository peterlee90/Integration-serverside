"""사전 → 벡터 DB + 역색인 구축. 사전 내용은 lexicon/source.py 가 가져온다 (원본은 AWS).

init_vector_db() 는 서버 시작 때 한 번, 그리고 POST /lexicon/reload 로 부를 때마다 처음부터 다시 만든다.
"""
import logging
import os
import re
from collections import defaultdict

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from config import COLLECTION_NAME, DATA_DIR, EMBED_BATCH_SIZE, EMBED_DEVICE, EMBED_MODEL_NAME, VERBS_FILE
from lexicon.source import load_entries
from lexicon.verbs import build_phrasal_regex, get_verb_forms, load_irregular_verbs

logger = logging.getLogger(__name__)

embed_model = SentenceTransformer(EMBED_MODEL_NAME, device=EMBED_DEVICE)
qdrant = QdrantClient(":memory:")

INVERTED_INDEX = defaultdict(set)   # 단어(활용형) → 그 단어가 들어간 표제어들
TERM_REGEX_CACHE = {}               # 표제어 → 문장에서 찾는 정규식
TERM_DOMAINS = defaultdict(set)     # 표제어 → 그 표제어가 실린 분야들 (분야를 정해 놓고 찾을 때 쓴다)

# 문장에서 표제어를 찾을 때 retrieve.py 가 기호를 지우고 찾는다 ("alley-ooped" → "alleyooped").
# 표제어도 똑같이 지워서 색인해야 하이픈·아포스트로피가 든 표제어(alley-oop, 3-and-d)가 걸린다.
_SYMBOLS = re.compile(r"[^a-z0-9\s]")


def init_vector_db() -> int:
    """사전을 처음부터 다시 만들고, 들어간 항목 수를 돌려준다."""
    load_irregular_verbs(os.path.join(DATA_DIR, VERBS_FILE))
    entries = load_entries()

    # 한 표제어에 품사가 여럿이면(alley-oop: 명사·동사) 하나라도 동사일 때 활용형까지 찾는다
    verbs = {term for _, term, pos, *_ in entries if pos == "verb"}
    index, regexes, domains, texts, payloads = defaultdict(set), {}, defaultdict(set), [], []
    for dom, term, pos, mean, en_ex, kr_ex in entries:
        _index_term(term, term in verbs, index, regexes)
        domains[term].add(dom)
        texts.append(f"[{term}] {en_ex}")
        payloads.append({"domain": dom, "term": term, "pos": pos, "meaning": mean,
                         "en_example": en_ex, "kr_example": kr_ex})

    vectors = embed_model.encode(texts, batch_size=EMBED_BATCH_SIZE).tolist() if texts else []

    # 여기부터는 중간에 끊기지 않고 한 번에 바꾼다 (다시 읽기 도중에 번역 요청이 반쪽 사전을 보지 않게)
    _reset_collection()
    if vectors:
        qdrant.upsert(collection_name=COLLECTION_NAME, points=[
            PointStruct(id=i, vector=v, payload=p) for i, (v, p) in enumerate(zip(vectors, payloads))])
    INVERTED_INDEX.clear()
    INVERTED_INDEX.update(index)
    TERM_REGEX_CACHE.clear()
    TERM_REGEX_CACHE.update(regexes)
    TERM_DOMAINS.clear()
    TERM_DOMAINS.update(domains)
    logger.info(f"[사전 벡터 DB 완료] 총 {len(vectors)}개 인코딩, 표제어 {len(regexes)}개.")
    return len(vectors)


def _reset_collection():
    if qdrant.collection_exists(collection_name=COLLECTION_NAME):
        qdrant.delete_collection(collection_name=COLLECTION_NAME)
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=embed_model.get_sentence_embedding_dimension(),
                                    distance=Distance.COSINE),
    )


def _index_term(term: str, is_verb: bool, index: dict, regexes: dict):
    """표제어 정규식을 만들고 역색인에 등록 (같은 표제어는 처음 한 번만)."""
    if term in regexes:
        return
    plain = " ".join(_SYMBOLS.sub("", term).split())   # 기호를 지운 모양으로 찾는다
    if not plain:
        return
    regexes[term] = re.compile(build_phrasal_regex(plain, "verb" if is_verb else ""), re.IGNORECASE)
    for w in plain.split():
        if is_verb:
            for form in get_verb_forms(w):
                index[form.lower()].add(term)
        else:
            index[w.lower()].add(term)
