"""사전 내용 가져오기. 원본은 AWS 수집기 DB 하나이고, 이 서버는 시작할 때(또는 다시 읽기 때) 받아 오기만 한다.

순서: ① AWS 에서 받기 → ② 실패하면 지난번에 받아 둔 보관본(data/lexicon_cache.json) → ③ 둘 다 없으면 그 분야는 비어 있음
그리고 data/*.txt 중 AWS 가 관리하지 않는 분야(general 등)만 추가로 읽는다.
토큰은 서버 환경변수 BATCH_TOKEN (일괄 번역 입구와 같은 값).
"""
import glob
import json
import logging
import os

import httpx

from config import DATA_DIR, LEXICON_CACHE_FILE, LEXICON_TIMEOUT_SEC, LEXICON_URL, VERBS_FILE

logger = logging.getLogger(__name__)

_FIELDS = ("domain", "term", "pos", "meaning", "en_example", "kr_example")
_NO_KR_EXAMPLE = "번역 없음"


def load_entries() -> list:
    """[(도메인, 표제어(소문자), 품사, 뜻, 영예문, 한예문), ...]"""
    remote = _fetch_remote()
    if remote is None:
        remote = _read_cache()
    remote_domains = {e[0] for e in remote}
    local = [e for e in _read_local_files() if e[0] not in remote_domains]
    logger.info(f"[사전] AWS {len(remote)}개 (분야: {sorted(remote_domains)}), 로컬 파일 {len(local)}개")
    return remote + local


def _fetch_remote() -> list | None:
    """AWS 에서 받은 항목들. 못 받으면 None."""
    token = os.environ.get("BATCH_TOKEN", "").strip()
    if not LEXICON_URL or not token:
        logger.warning("[사전] LEXICON_URL 또는 BATCH_TOKEN 이 없어서 AWS 에서 받지 않음")
        return None
    try:
        res = httpx.get(LEXICON_URL, headers={"X-Batch-Token": token}, timeout=LEXICON_TIMEOUT_SEC)
        res.raise_for_status()
        entries = res.json()["entries"]
    except Exception as e:
        logger.error(f"[사전] AWS 에서 받기 실패 → 보관본 사용: {type(e).__name__}: {e}")
        return None
    if not entries:
        logger.error("[사전] AWS 가 빈 사전을 줌 → 보관본 사용")
        return None
    with open(_cache_path(), "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False)
    logger.info(f"[사전] AWS 에서 {len(entries)}개 받음 ({LEXICON_URL})")
    return [_as_tuple(e) for e in entries]


def _read_cache() -> list:
    path = _cache_path()
    if not os.path.exists(path):
        logger.error("[사전] 보관본도 없음 → AWS 가 관리하는 분야는 비어 있는 채로 시작")
        return []
    with open(path, "r", encoding="utf-8") as f:
        entries = json.load(f)
    logger.warning(f"[사전] 보관본에서 {len(entries)}개 읽음 (최신이 아닐 수 있음)")
    return [_as_tuple(e) for e in entries]


def _read_local_files() -> list:
    """data/*.txt (한 줄: 도메인 | 표제어 | 품사 | 뜻 | 영어 예문 | 한국어 예문(생략 가능))"""
    entries = []
    for path in glob.glob(os.path.join(DATA_DIR, "*.txt")):
        if VERBS_FILE in path:
            continue
        with open(path, "r", encoding="utf-8-sig") as f:
            for line in f:
                parts = [p.strip() for p in line.replace("\ufeff", "").split("|")]
                if len(parts) >= 6:
                    entries.append((parts[0], parts[1].lower(), *parts[2:6]))
                elif len(parts) == 5:
                    entries.append((parts[0], parts[1].lower(), *parts[2:5], _NO_KR_EXAMPLE))
    return entries


def _as_tuple(entry: dict) -> tuple:
    domain, term, pos, meaning, en_example, kr_example = (str(entry.get(k, "")).strip() for k in _FIELDS)
    return (domain, term.lower(), pos, meaning, en_example, kr_example or _NO_KR_EXAMPLE)


def _cache_path() -> str:
    return os.path.join(DATA_DIR, LEXICON_CACHE_FILE)
