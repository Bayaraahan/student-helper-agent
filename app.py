import os
from typing import Callable

import gradio as gr

from agent import AgentResult, run_agent


def build_app(
    ask: Callable[..., AgentResult] = run_agent,
    *,
    example_notices: bool | None = None,
) -> gr.Blocks:
    if example_notices is None:
        example_notices = os.getenv("NOTICE_EXAMPLE_MODE", "1") != "0"

    def submit(question: str, pending: str | None):
        result = ask(question, previous_question=pending)
        answer = result.answer
        evidence = result.evidence
        if example_notices and evidence:
            answer = f"[예시 공지 기준] {answer}"
            evidence = f"[테스트용 예시 공지]\n{evidence}"
        next_pending = None
        if not question.strip():
            next_pending = pending
        elif result.needs_clarification:
            next_pending = f"{pending}\n{question.strip()}" if pending else question.strip()
        return answer, evidence, result.calls, next_pending, ""

    with gr.Blocks(title="유학생 학사 공지 도우미", analytics_enabled=False) as demo:
        gr.Markdown("# 유학생 학사 공지 도우미")
        if example_notices:
            gr.Markdown("현재 검색 결과는 테스트용 예시 공지입니다.")
        pending = gr.State(None)
        question = gr.Textbox(label="질문", placeholder="예) 외국인 유학생 장학금 신청 마감까지 며칠 남았어?")
        send = gr.Button("질문 보내기", variant="primary")
        answer = gr.Textbox(label="답변", interactive=False, lines=2)
        evidence = gr.Textbox(label="공지 근거", interactive=False, lines=3)
        calls = gr.JSON(label="실행된 도구")
        gr.on(
            triggers=[send.click, question.submit], fn=submit,
            inputs=[question, pending], outputs=[answer, evidence, calls, pending, question], api_name="ask",
        )
    return demo


if __name__ == "__main__":
    build_app().launch()
