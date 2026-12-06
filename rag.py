# rag.py — 바야르 담당 (RAG)
# agent.py 에서 from rag import search_notice 로 불러서 사용

#setting
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).parent / 'data' / 'notices' # 공지 파일 폴더 
EMBED_MODEL = 'BAAI/bge-m3'             # 다국어 임베딩 모델
TOP_K = 1 # 가장 비슷한 공지 1
MIN_SCORE = 0.58 # 이보다 낮으면 관련 공지 없음

#read file
def load_notices():
    """data/notices 의 .md 파일을 읽어 [(파일명, 내용), ...] 로 돌려준다.""" #docstring
    notices = [] #hooson jagsaalt uusgene, medegdluud end tsuglana
    for path in sorted(DATA_DIR.glob('*.md')): 
        text = path.read_text(encoding='utf-8').strip() #ehni suulin hooson mur arilgana
        notices.append((path.name, text)) #file ner aguulga jagsaaltand nemne
    return notices 

#vector bolgoj faiss index baiguulah
_model = None    #embedding model
_index = None    #faiss index
_notices = []    

def _build():
    global _model, _index, _notices
    _notices = load_notices()
    _model = SentenceTransformer(EMBED_MODEL)
    texts = [text for _, text in _notices]
    vecs = _model.encode(texts, normalize_embeddings=True) #문장 → 벡터
    _index = faiss.IndexFlatIP(vecs.shape[1])
    _index.add(np.array(vecs, dtype='float32'))

#search agent.py duudah function
def search_notice(query: str) -> str:
    """학교 공지에서 query와 관련된 내용을 검색해서 문자열로 돌려준다.
    기숙사, TOPIK, 등록금, 장학금, 수강신청, 알바(시간제취업), 증명서 공지를 찾는다."""
    if _index is None:
        _build()
    q = _model.encode([query], normalize_embeddings=True)
    scores, ids = _index.search(np.array(q, dtype='float32'), TOP_K)
    results = []
    for score, i in zip(scores[0], ids[0]):
        if score < MIN_SCORE: # 무관한 질문이면 공지를 돌려주지 않음
            continue
        name, text = _notices[i]
        results.append(f'[출처: {name} | 유사도 {score:.2f}]\n{text}')
    return '\n\n'.join(results)
                                
    
