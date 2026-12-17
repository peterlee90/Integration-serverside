"""서버 전역 설정값. 숫자·경로·모델 이름은 전부 여기서 바꾼다."""

# ---- 서버 ----
HOST = "0.0.0.0"
PORT = 8081

# ---- 데이터 파일 (실행 위치 기준 상대 경로) ----
DATA_DIR = "data"
QUICK_MATCH_FILE = "quick.json"
VERBS_FILE = "verbs.txt"

# ---- AWS 수집기 (사전의 원본). 서버 시작 때 사전을 받아 오고, 이 서버의 주소를 알려 준다 ----
# 토큰은 여기 적지 않는다 → 서버 환경변수 BATCH_TOKEN
COLLECTOR_URL = "https://speakmore.uk/collector"
LEXICON_URL = f"{COLLECTOR_URL}/lexicon"     # 서버 시작 때와 POST /lexicon/reload 때 여기서 받는다
LEXICON_TIMEOUT_SEC = 60
LEXICON_CACHE_FILE = "lexicon_cache.json"   # 지난번에 받은 사전 보관본 (AWS 에 못 닿을 때 대신 쓴다)

# ---- LLM (SGLang OpenAI 호환 서버, 같은 Pod 안) ----
LLM_BASE_URL = "http://localhost:8000/v1"
LLM_API_KEY = "EMPTY"
MODEL_NAME = "kakaocorp/kanana-1.5-8b-instruct-2505"   # 베이스: 토크나이저 + 요약·제안·중국어 보정

# 번역에 쓸 LoRA 어댑터 이름 (SGLang --lora-paths 의 "이름=경로" 에서 이름 부분)
# "" 로 두면 어댑터 없이 베이스로 번역
TRANSLATE_ADAPTER = "daily"
TRANSLATE_MODEL_NAME = f"{MODEL_NAME}:{TRANSLATE_ADAPTER}" if TRANSLATE_ADAPTER else MODEL_NAME

# ---- 임베딩 / 벡터 DB ----
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBED_DEVICE = "cuda"
COLLECTION_NAME = "hybrid_dictionary"
EMBED_BATCH_SIZE = 32
SEARCH_LIMIT = 100
RETRIEVE_TOP_K = 4

# ---- 방별 대화 상태 (rooms/state.py) ----
ROOM_MAX_TURNS = 30              # 방마다 보관하는 최근 대화 턴 수 (양쪽 화자 합쳐서)
ROOM_IDLE_TTL_SEC = 3 * 60 * 60  # 이 시간 동안 요청 없는 방은 메모리에서 지움 (초)
DEFAULT_DOMAIN = "league"        # 방이 처음 생길 때의 사전 도메인

# ---- 번역 ----
HISTORY_TURNS = 3            # 번역 문맥으로 넣는 이전 턴 수 (0 이면 문맥 안 넣음 = 학습 때와 같은 조건)
TRANSLATE_TEMPERATURE = 0.1
TRANSLATE_MAX_TOKENS = 60      # 번역 1줄이면 충분
TRANSLATE_STOP = ["\n"]        # 첫 줄만 받고 끊음 (학습·평가 때와 같음)

# ---- 일괄 번역 (POST /translate/batch): 용어 사전 수집기가 댓글 문장을 의역할 때 쓴다 ----
# 토큰은 여기 적지 않는다 → 서버 환경변수 BATCH_TOKEN 으로만 넣는다 (없으면 입구가 꺼져 있음)
BATCH_MAX_TOKENS = 120       # 댓글 문장은 통화 자막보다 길어서 번역 길이 상한을 따로 둔다
BATCH_MAX_ITEMS = 50         # 요청 한 번에 받는 문장 수 상한
BATCH_CONCURRENCY = 8        # LLM 에 동시에 보내는 문장 수

# ---- 중국어 섞임 보정 ----
FIX_TEMPERATURE = 0.1
FIX_MAX_TOKENS = 50

# ---- 요약 / 답장 제안 ----
SUGGEST_TEMPERATURE = 0.2    # 환각 방지를 위해 낮춤
SUGGEST_MAX_TOKENS = 300     # 요약 + 제안 3개
SUMMARY_MAX_TOKENS = 120     # 요약만
SUGGEST_TURNS = 6            # 제안 만들 때 넣는 최근 대화 턴 수 (양쪽 화자 합쳐서)
SUMMARY_MAX_KEYWORDS = 8     # 요약 키워드 사람별 최대 개수
SUGGEST_MAX_WORDS = 12       # 제안 한 문장 최대 단어 수
SUGGEST_JSON_SCHEMA = True   # SGLang 구조화 출력으로 JSON 강제 (에러 나면 False 로)

# ---- 제안 카드를 눌렀을 때 이어 붙이는 문장 (POST /suggest/expand) ----
EXPAND_MAX_SENTENCES = 2     # 카드 문장 뒤에 덧붙이는 문장 수 (카드 1 + 이 값 = 최대 3문장)
EXPAND_MAX_TOKENS = 120      # 덧붙이는 문장(영어 + 한국어 뜻) 생성 한도

# ---- "내가 하고 싶은 말" (POST /say/stream): 한국어 → 상황에 맞는 영어 ----
SAY_PROVIDERS = ["kanana", "claude"]   # 카드로 보여줄 모델들 (하나만 쓰려면 하나만 남김)
SAY_MAX_SENTENCES = 2                  # 영어 문장 수 한도
SAY_MAX_TOKENS = 150                   # 영어 + 한국어 뜻 생성 한도
SAY_TEMPERATURE = 0.3

# Claude API. 키는 여기 적지 않는다 → 서버 환경변수 ANTHROPIC_API_KEY 로만 넣는다
CLAUDE_API_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_API_VERSION = "2023-06-01"
CLAUDE_MODEL = "claude-haiku-5-5"      # 빠르고 싼 모델. 품질을 올리려면 "claude-sonnet-5-5"
CLAUDE_TIMEOUT_SEC = 20
