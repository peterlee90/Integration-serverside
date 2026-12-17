"""POST /translate/batch — 문장 여러 개를 서로 독립으로 번역 (용어 사전 수집기 전용).

/translate/stream 과 같은 번역 경로(사전 검색 → 학습 때와 같은 프롬프트 → LoRA 어댑터)를 쓰되,
  - 방(room)이 없다: 이전 대화를 문맥에 넣지 않고, 번역 결과를 방에 저장하지도 않는다
  - quick.json 은 건너뛴다 (수집기는 모델이 실제로 한 번역이 필요하다)
  - 사전을 찾을 분야를 문장마다 직접 받고, 그 분야(+ 공통 general)의 사전만 본다. 다른 분야와 섞이지 않는다
헤더 X-Batch-Token 이 서버 환경변수 BATCH_TOKEN 과 같아야 한다. 환경변수가 없으면 이 입구는 꺼져 있다.
"""
import asyncio
import hmac
import logging
import os
import re
import time

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

from config import (
    BATCH_CONCURRENCY, BATCH_MAX_ITEMS, BATCH_MAX_TOKENS,
    TRANSLATE_MODEL_NAME, TRANSLATE_STOP, TRANSLATE_TEMPERATURE,
)
from lexicon.retrieve import retrieve_hybrid
from llm.client import build_prompt, complete
from llm.prompts import SYSTEM_PROMPT, translation_prompt
from llm.stream_cleaner import TranslationStreamCleaner
from llm.tasks import fix_chinese_part

logger = logging.getLogger(__name__)
router = APIRouter()

GENERAL_DOMAIN = "general"   # 분야와 상관없이 쓰는 공통 표현 사전

# 정리기는 토막 단위로 받아야 중국어를 잡아낸다 → 한자 덩어리와 나머지 덩어리로 잘라서 넣는다
_CHUNKS = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]+|[^\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]+")


class BatchItem(BaseModel):
    id: int | str            # 수집기 쪽 후보 문장 id (그대로 돌려준다)
    text: str
    domain: str              # league / gym / basketball


class BatchRequest(BaseModel):
    items: list[BatchItem]


def _check_token(token: str | None):
    expected = os.environ.get("BATCH_TOKEN", "").strip()
    if not expected:
        raise HTTPException(503, "BATCH_TOKEN 환경변수가 없어서 일괄 번역 입구가 꺼져 있음")
    if not token or not hmac.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(401, "X-Batch-Token 이 틀림")


async def _clean(raw: str) -> str:
    """<think> 구간 제거 + 섞여 나온 중국어 보정 (스트리밍 번역과 같은 정리기)."""
    cleaner = TranslationStreamCleaner(fix_chinese_part)
    for chunk in _CHUNKS.findall(raw):
        async for _ in cleaner.feed(chunk):
            pass
    async for _ in cleaner.flush():
        pass
    return cleaner.text


async def _translate_one(item: BatchItem, limit: asyncio.Semaphore) -> dict:
    """문장 하나. 실패해도 다른 문장은 계속 가도록 오류를 결과에 담아 돌려준다."""
    out = {"id": item.id, "translation": "", "matches": [], "error": ""}
    text = item.text.strip()
    if not text:
        out["error"] = "빈 문장"
        return out
    try:
        matches, _ = retrieve_hybrid(text, item.domain, only_domains={item.domain, GENERAL_DOMAIN})
        out["matches"] = [{"term": m["term"], "meaning": m["meaning"]} for m in matches]
        prompt = build_prompt([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": translation_prompt(text, matches)},
        ])
        async with limit:
            response = await complete(
                prompt, temperature=TRANSLATE_TEMPERATURE, max_tokens=BATCH_MAX_TOKENS,
                stop=TRANSLATE_STOP, model=TRANSLATE_MODEL_NAME,
            )
        out["translation"] = await _clean(response.choices[0].text)
    except Exception as e:
        logger.warning(f"[BATCH] id={item.id} 실패: {type(e).__name__}: {e}")
        out["error"] = f"{type(e).__name__}: {e}"
    return out


@router.post("/translate/batch")
async def translate_batch(payload: BatchRequest, x_batch_token: str | None = Header(default=None)):
    _check_token(x_batch_token)
    if len(payload.items) > BATCH_MAX_ITEMS:
        raise HTTPException(413, f"한 번에 최대 {BATCH_MAX_ITEMS}문장")

    t0 = time.time()
    limit = asyncio.Semaphore(BATCH_CONCURRENCY)
    results = await asyncio.gather(*[_translate_one(item, limit) for item in payload.items])
    failed = sum(1 for r in results if r["error"])
    logger.info(f"[BATCH] {len(results)}문장 (실패 {failed}) {(time.time() - t0):.2f}s")
    return {"model": TRANSLATE_MODEL_NAME, "results": results}
