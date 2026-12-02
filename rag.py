# rag.py — 바야르 담당 (RAG)
# agent.py 에서 from rag import search_notice 로 불러서 사용

#setting
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).parent / 'data' / 'notices' # 공지 파일 폴더 
EMBED_MODEL = 'BAAI/bge-m3'             # 다국어 임베딩 모델
TOP_K =2  # 가장 비슷한 공지 2개

#read file
def load_notices():
    """data/notices 의 .md 파일을 읽어 [(파일명, 내용), ...] 로 돌려준다.""" #docstring
    notices = [] #hooson jagsaalt uusgene, medegdluud end tsuglana
    for path in sorted(DATA_DIR.glob('*.md')): 
        text = path.read_text(encoding='utf-8').strip() #ehni suulin hooson mur arilgana
        notices.append((path.name, text)) #file ner aguulga jagsaaltand nemne
    return notices 

# TODO: 내일 3·4번 부분으로 교체 (지금은 테스트용 가짜 결과)
def search_notice(query: str) -> str:
    return "[공지] 테스트용 가짜 결과"
