"""AWS 수집기에 "지금 번역 서버 주소는 이거야" 하고 알린다 (서버 시작 때 한 번).

RunPod 는 Pod 를 새로 만들 때마다 주소가 바뀐다. AWS 쪽에 주소를 손으로 적어 두지 않고,
켜질 때마다 스스로 등록해서 AWS 가 항상 최신 주소를 알게 한다.
주소 = https://<Pod ID>-<포트>.proxy.runpod.net  (Pod ID 는 RunPod 가 넣어 주는 환경변수 RUNPOD_POD_ID)
"""
import logging
import os

import httpx

from config import COLLECTOR_URL, LEXICON_TIMEOUT_SEC, PORT

logger = logging.getLogger(__name__)


def announce_to_collector():
    """실패해도 서버는 그대로 뜬다 (통화 자막 번역은 이 등록과 상관없다)."""
    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    token = os.environ.get("BATCH_TOKEN", "").strip()
    if not pod_id or not token:
        logger.warning("[등록] RUNPOD_POD_ID 또는 BATCH_TOKEN 이 없어서 AWS 에 주소를 알리지 않음")
        return
    url = f"https://{pod_id}-{PORT}.proxy.runpod.net"
    try:
        res = httpx.post(f"{COLLECTOR_URL}/runpod/register", json={"url": url},
                         headers={"X-Batch-Token": token}, timeout=LEXICON_TIMEOUT_SEC)
        res.raise_for_status()
        logger.info(f"[등록] AWS 에 주소를 알림: {url}")
    except Exception as e:
        logger.error(f"[등록] AWS 에 주소 알리기 실패: {type(e).__name__}: {e}")
