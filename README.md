# student-helper-agent

외국인 신입 유학생을 위한 **학사 공지 도우미 에이전트** (생성형AI활용프로그래밍 6조: 바야르, 원철희)

한국어가 서툰 유학생이 "기숙사 신청 마감까지 며칠 남았어?"처럼 물으면, 학교 공지를 찾아 근거와 함께 보여 주고 마감일까지 남은 날짜를 계산합니다. 마감일을 확인할 수 없으면 추측하지 않고 보류합니다.

## 사용한 기술 (2개)

| 기술 | 파일 | 역할 |
|---|---|---|
| **RAG** (BGE-M3 임베딩 + FAISS) | `rag.py`, `data/notices/` | 질문과 가장 가까운 학교 공지 1개를 찾아 출처와 본문을 반환 (`search_notice`) |
| **도구 호출** (Ollama function calling) | `agent.py`, `tools.py` | 모델이 `search_notice`, `days_until` 도구를 골라 호출하고, Python이 한국 시간 기준으로 남은 날짜를 계산 |

화면은 **Gradio**(`app.py`)로 만들었고, 답변·공지 근거·실제 실행된 도구 기록을 함께 보여 줍니다.

## 폴더 구조

```
data/notices/   학교 공지 8개 (.md, 1파일 = 1공지)
rag.py          공지 임베딩·검색 → search_notice(query: str) -> str
tools.py        days_until(deadline) → 남은 날짜 계산
agent.py        Ollama 도구 호출 루프, 입력 검증, 되묻기
app.py          Gradio 화면
test_agent.py   에이전트 테스트 (모의 Ollama)
test_app.py     Gradio 출력 테스트
```

## 공지 데이터

- 01 계절학기, 02 기숙사, 03 TOPIK, 04 등록금 분할납부, 05 유학생 장학금, 07 재학증명서: 남서울대학교 홈페이지 공지와 외국인전형 모집요강을 바탕으로 작성 (각 파일에 출처 표시)
- 06 시간제취업, 08 기숙사 잔류: 실제 공지를 찾지 못해 **시연용 가상 공지**로 표시
- 마감일 계산이 필요한 공지에는 `- 신청 마감: YYYY-MM-DD` 줄이 있습니다.

## 실행 방법

### Google Colab (T4 GPU)

런타임 → 런타임 유형 변경 → **T4 GPU**로 바꾼 뒤, 아래를 셀에 차례로 넣어 실행합니다.

```python
# 셀 1. 코드 받기
%cd /content
!git clone https://github.com/Bayaraahan/student-helper-agent.git
%cd /content/student-helper-agent
!pip install -q -r requirements.txt
```

```python
# 셀 2. Ollama 설치·실행, 모델 받기 (5~10분)
!apt-get update -qq && apt-get install -y -qq zstd pciutils lshw > /dev/null
!curl -fsSL https://ollama.com/install.sh | sh > /dev/null
!nohup ollama serve > /content/ollama.log 2>&1 &
!sleep 5; ollama pull qwen2.5:14b > /dev/null; ollama run qwen2.5:14b "안녕" > /dev/null; ollama ps
```

```python
# 셀 3. Gradio 실행 (나오는 gradio.live 링크로 접속)
%env OLLAMA_MODEL=qwen2.5:14b
from app import build_app
build_app(example_notices=False).launch(share=True)
```

- 셀 2 끝의 `ollama ps`에서 PROCESSOR가 `100% GPU`인지 확인합니다. `CPU`로 나오면 런타임 유형이 T4 GPU인지 확인한 뒤 다시 실행합니다.
- 첫 질문은 모델을 불러오느라 20~40초 걸릴 수 있습니다.
- 예시 질문: `기숙사 신청 마감까지 며칠 남았어?` → `신청까지 며칠 남았어?` → `기숙사 신청이요` → `유학생 장학금 신청 마감까지 며칠 남았어?`

### 로컬 (Ollama가 설치된 GPU 환경)

```bash
git clone https://github.com/Bayaraahan/student-helper-agent.git
cd student-helper-agent
pip install -r requirements.txt
ollama pull qwen2.5:14b
export OLLAMA_MODEL=qwen2.5:14b
python app.py
```

| 환경 변수 | 기본값 | 설명 |
|---|---|---|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama 서버 주소 |
| `OLLAMA_MODEL` | `qwen3:8b` | 사용할 모델 |
| `NOTICE_EXAMPLE_MODE` | `1` | `1`이면 답변에 예시 공지 표시 |

## 테스트

```bash
python -m unittest test_agent test_app
```

테스트는 모의 Ollama 응답으로 실행되며, 아래 경우를 확인합니다.

| 질문 | 기대 동작 |
|---|---|
| 등록금 분할납부 신청 마감까지 며칠? | `search_notice` → `days_until` 호출 |
| 신청까지 며칠 남았어? | 도구 호출 없이 어떤 신청인지 되물음 |
| 유학생 장학금 신청 마감 | 공지에 마감일이 없어 계산 보류 |
| 도서관 연체료 | 관련 공지 없음 → 확인 불가 안내 |

## 보안·윤리

- 질문과 대화를 파일로 저장하지 않으며, API 키·비밀번호를 사용하지 않습니다.
- 마감일이 없거나 공지가 질문과 맞지 않으면 추측하지 않고 보류하고, 근거 파일명을 보여 줍니다.
- 가상 공지는 파일 안에 '시연용 가상 공지'라고 표시했습니다.
- 단위 테스트는 모의 Ollama 응답으로 실행하고, 실제 동작은 Colab T4 GPU에서 Ollama(qwen2.5:14b)로 확인했습니다 (2026-12-06~09).

## 역할 분담

- **바야르**: 공지 데이터 수집·작성, `rag.py` (RAG 검색)
- **원철희**: `tools.py`, `agent.py`, `app.py`, 테스트
