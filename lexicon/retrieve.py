"""문장에 들어 있는 사전 표제어 찾기 (역색인 + 정규식 → 벡터 검색으로 뜻 고르기)."""
import re
from collections import defaultdict

from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from config import COLLECTION_NAME, RETRIEVE_TOP_K, SEARCH_LIMIT
from lexicon.store import INVERTED_INDEX, TERM_DOMAINS, TERM_REGEX_CACHE, embed_model, qdrant

_SYMBOLS = re.compile(r"[^a-z0-9\s]")
_POSSESSIVE = re.compile(r"['’]s\b")     # Vi's, Cait's 의 's


def retrieve_hybrid(user_input: str, last_active_domain: str, top_k: int = RETRIEVE_TOP_K,
                    only_domains: set | None = None):
    """(매칭된 표제어 목록[점수순, 최대 top_k], 이번 턴의 도메인) 을 돌려준다.

    only_domains 를 주면 그 분야의 사전만 본다. 다른 분야의 표제어는 글자가 같아도 걸리지 않는다.
    (일괄 번역은 문장의 분야를 알고 있어서 이걸 쓴다. 통화 자막은 분야를 문장에서 알아내야 해서 안 쓴다.)
    """
    present_terms = _find_present_terms(user_input, only_domains)
    if not present_terms:
        return [], last_active_domain

    term_groups = _search_meanings(user_input, present_terms, only_domains)

    resolved = []
    for term, items in term_groups.items():
        best = _pick_meaning(items, last_active_domain)
        resolved.append({
            "term": term, "domain": best["domain"], "pos": best["pos"],
            "meaning": best["meaning"], "score": best["score"],
        })

    domains = [m["domain"] for m in resolved]
    new_domain = max(set(domains), key=domains.count) if domains else last_active_domain
    return sorted(resolved, key=lambda x: x["score"], reverse=True)[:top_k], new_domain


def _find_present_terms(user_input: str, only_domains: set | None) -> set:
    """문장에 실제로 들어 있는 표제어. 더 긴 표제어에 포함된 짧은 건 뺀다.

    문장을 두 가지 모양으로 본다: 기호만 지운 것("archangels staff")과 소유격 's 를 뗀 것("vi ultimate").
    앞의 것만 보면 "Vi's ultimate" 가 "vis ultimate" 가 되어 표제어 vi 를 못 찾는다.
    """
    lowered = user_input.lower()
    shapes = {_SYMBOLS.sub("", lowered).strip(), _SYMBOLS.sub("", _POSSESSIVE.sub("", lowered)).strip()}

    candidates = set()
    for shape in shapes:
        for w in set(re.findall(r"\b\w+\b", shape)):
            candidates.update(INVERTED_INDEX.get(w, ()))
    if only_domains:
        candidates = {t for t in candidates if TERM_DOMAINS[t] & only_domains}

    found = {t for t in candidates if any(TERM_REGEX_CACHE[t].search(shape) for shape in shapes)}
    return {t for t in found if not any(t != other and t in other for other in found)}


def _search_meanings(user_input: str, terms: set, only_domains: set | None) -> dict:
    """표제어별로 후보 뜻들을 문장과의 유사도 점수와 함께 모은다.

    표제어마다 따로 검색한다. 한꺼번에 검색하면 예문이 많은 표제어가 결과를 다 차지해서
    다른 표제어가 밀려난다 (롤 사전처럼 한 표제어에 예문이 수십 개일 때).
    """
    query = embed_model.encode(user_input).tolist()
    domain_filter = ([FieldCondition(key="domain", match=MatchAny(any=list(only_domains)))]
                     if only_domains else [])

    groups = defaultdict(list)
    for term in terms:
        term_filter = Filter(must=[FieldCondition(key="term", match=MatchValue(value=term))] + domain_filter)
        result = qdrant.query_points(
            collection_name=COLLECTION_NAME, query=query, query_filter=term_filter, limit=SEARCH_LIMIT)
        for hit in result.points:
            p = hit.payload
            groups[term].append({
                "domain": p["domain"], "meaning": p["meaning"],
                "pos": p["pos"], "score": hit.score,
            })
    return groups


def _pick_meaning(items: list, last_active_domain: str) -> dict:
    """직전 도메인과 같은 뜻이 있으면 그중 최고점, 없으면 전체 최고점."""
    same_domain = [x for x in items if x["domain"] == last_active_domain]
    return max(same_domain or items, key=lambda x: x["score"])
