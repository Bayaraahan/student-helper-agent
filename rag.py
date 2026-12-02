# rag.py — 바야르 담당 (RAG)
# agent.py 에서 from rag import search_notice 로 불러서 사용


def search_notice(query: str) -> str:
    """학교 공지에서 query와 관련된 내용을 검색해서 문자열로 돌려준다."""
    # TODO: 임베딩 + 벡터DB 검색으로 교체 (지금은 테스트용 가짜 결과)
    return "[공지] 외국인 유학생 장학금 신청 마감: 2026-12-10 / 문의: 국제교류팀"
