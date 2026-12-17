"""POST /lexicon/reload — 재시작 없이 AWS 에서 사전을 다시 받아 온다 (AWS 수집기가 사전이 바뀌었을 때 부른다).

헤더 X-Batch-Token 이 서버 환경변수 BATCH_TOKEN 과 같아야 한다.
"""
import logging
import time

from fastapi import APIRouter, Header

from api.batch import _check_token
from lexicon.store import init_vector_db

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/lexicon/reload")
async def reload_lexicon(x_batch_token: str | None = Header(default=None)):
    _check_token(x_batch_token)
    t0 = time.time()
    count = init_vector_db()     # 끝날 때까지 다른 요청은 잠깐 기다린다 (사전이 반쪽인 순간이 없도록)
    seconds = round(time.time() - t0, 1)
    logger.info(f"[사전] 다시 읽기 완료: {count}개, {seconds}s")
    return {"count": count, "seconds": seconds}
