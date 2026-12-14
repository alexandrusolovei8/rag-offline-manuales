"""P4 · Interfaz Gradio mínima. TODO(P4): mostrar fuentes con página, TTFT y tokens cacheados."""
import argparse

import _path  # noqa: F401
from ragcar.config import load_config
from ragcar.pipeline import RAGPipeline

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/base.yaml")
a = ap.parse_args()

import gradio as gr  # noqa: E402

pipe = RAGPipeline(load_config(a.config))
pipe.build_index()


def respond(message, history):
    r = pipe.answer(message)
    fuentes = "\n".join(f"- {c.chunk.doc_id}, p. {c.chunk.pages}" for c in r.contexts)
    g = r.generation
    return f"{r.answer}\n\n**Fuentes**\n{fuentes}\n\n_TTFT: {g.ttft_s:.3f}s · tokens cacheados: {g.cached_tokens}_"


gr.ChatInterface(respond, title="Asistente de manuales de coche (100 % local)").launch()
