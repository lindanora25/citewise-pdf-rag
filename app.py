import os
import gradio as gr

from src.rag import answer_question, summarize_pdf, retrieve_evidence

DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
DEFAULT_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def ui_answer(pdf_path: str, question: str, model_name: str, temperature: float):
    if not pdf_path:
        return "Please upload a PDF."
    if not question or not question.strip():
        return "Please type a question."

    ans, sources = answer_question(
        file_path=pdf_path,
        question=question,
        model_name=model_name,
        temperature=temperature,
        base_url=DEFAULT_BASE_URL,
    )
    evidence = retrieve_evidence(pdf_path, question, k=2)
    evidence_text = "\n\n".join(evidence) if evidence else "(no retrieved chunks)"

    sources_text = (
        "\n".join([f"- {s}" for s in sources]) if sources else "- (no pages available)"
    )
    answer_text = f"{ans}\n\nSources:\n{sources_text}"
    return answer_text, evidence_text


def ui_summarize(pdf_path: str, model_name: str, temperature: float):
    if not pdf_path:
        return "Please upload a PDF."

    summary, sources = summarize_pdf(
        file_path=pdf_path,
        model_name=model_name,
        temperature=temperature,
        base_url=DEFAULT_BASE_URL,
    )
    sources_text = (
        "\n".join([f"- {s}" for s in sources]) if sources else "- (no pages available)"
    )
    return f"{summary}\n\nSources:\n{sources_text}"


with gr.Blocks(title="Local PDF RAG Assistant") as demo:
    gr.Markdown(
        "# 📄 CiteWise: Local PDF RAG Assistant (Ollama + Citations) \nUpload a PDF, ask questions, or generate a summary. Answers include page citations."
    )

    with gr.Row():
        pdf_in = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath")
        model_in = gr.Dropdown(
            label="Ollama model",
            choices=["llama3.1", "mistral", "phi3", "qwen2.5"],
            value=DEFAULT_MODEL,
            allow_custom_value=True,
        )

    temp_in = gr.Slider(
        label="Temperature", minimum=0.0, maximum=1.0, value=0.2, step=0.05
    )

    with gr.Tab("Ask a question"):
        q_in = gr.Textbox(
            label="Question", lines=2, placeholder="e.g., What is the return policy?"
        )
        q_out = gr.Textbox(label="Answer", lines=12)

        with gr.Accordion("Retrieved evidence (top chunks)", open=False):
            ev_out = gr.Textbox(label="Evidence", lines=10)

        gr.Button("Answer").click(
            fn=ui_answer,
            inputs=[pdf_in, q_in, model_in, temp_in],
            outputs=[q_out, ev_out],
        )

    with gr.Tab("Summarize"):
        s_out = gr.Textbox(label="Summary", lines=16)
        gr.Button("Summarize PDF").click(
            fn=ui_summarize, inputs=[pdf_in, model_in, temp_in], outputs=s_out
        )

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.getenv("PORT", "7860")),
    share=bool(os.getenv("GRADIO_SHARE", "")),
)
