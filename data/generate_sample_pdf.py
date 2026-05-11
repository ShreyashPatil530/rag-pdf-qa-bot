"""Run this once to generate the sample PDF: python data/generate_sample_pdf.py"""
from fpdf import FPDF
import os


def add_section(pdf: FPDF, title: str, body: str):
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(60, 60, 180)
    pdf.cell(0, 10, title, ln=True)
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_text_color(30, 30, 30)
    pdf.multi_cell(0, 6.5, body)
    pdf.ln(4)


def create_sample_pdf():
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(20, 20, 20)

    # ── Page 1 ──────────────────────────────────────────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(20, 20, 80)
    pdf.cell(0, 14, "Artificial Intelligence: A Modern Overview", ln=True, align="C")
    pdf.set_font("Helvetica", "I", 10)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 7, "Sample Reference Document  |  PDF Q&A Bot Demo", ln=True, align="C")
    pdf.ln(8)

    add_section(pdf, "1. Introduction to Artificial Intelligence",
        "Artificial Intelligence (AI) refers to the simulation of human intelligence in machines. "
        "The term was coined by John McCarthy in 1956 at the Dartmouth Conference. Modern AI encompasses "
        "machine learning, deep learning, natural language processing (NLP), and computer vision.\n\n"
        "AI systems are categorised as Narrow AI (task-specific) or General AI (human-level cognition). "
        "Today, all commercial AI products are Narrow AI. Examples include recommendation engines, "
        "language translation, and autonomous vehicles."
    )

    add_section(pdf, "2. Machine Learning",
        "Machine Learning (ML) is a branch of AI that enables systems to learn from data without explicit "
        "programming. The three main paradigms are:\n"
        "  • Supervised Learning  —  trained on labelled data (e.g. spam detection, image classification)\n"
        "  • Unsupervised Learning  —  finds hidden patterns in unlabelled data (e.g. clustering, PCA)\n"
        "  • Reinforcement Learning  —  learns via rewards and penalties (e.g. game playing, robotics)\n\n"
        "Popular frameworks: TensorFlow, PyTorch, Scikit-learn, XGBoost."
    )

    add_section(pdf, "3. Large Language Models (LLMs)",
        "Large Language Models are neural networks trained on massive text corpora using the Transformer "
        "architecture (Vaswani et al., 2017 — 'Attention Is All You Need'). Notable LLMs include:\n"
        "  • GPT-4 by OpenAI — powers ChatGPT\n"
        "  • LLaMA 3.3 70B by Meta — open-source, state-of-the-art\n"
        "  • Claude by Anthropic — strong reasoning and safety focus\n"
        "  • Gemini by Google — multimodal (text + image + audio)\n\n"
        "Key concepts: tokenisation, context windows, attention mechanisms, RLHF fine-tuning."
    )

    # ── Page 2 ──────────────────────────────────────────────────────────────
    pdf.add_page()

    add_section(pdf, "4. AI Agents and Agentic Frameworks",
        "AI Agents are autonomous systems that perceive their environment, reason, and take actions to "
        "achieve goals. Leading frameworks:\n"
        "  • LangChain  —  composable chains for LLM-powered apps with tools and memory\n"
        "  • LangGraph  —  graph-based stateful agent workflows; supports loops and branching\n"
        "  • CrewAI     —  multi-agent teams where specialised agents collaborate\n"
        "  • AutoGen    —  Microsoft framework for conversational multi-agent systems\n\n"
        "RAG (Retrieval-Augmented Generation) grounds LLM responses in real documents by retrieving "
        "semantically similar chunks from a vector database before generating the answer. "
        "This dramatically reduces hallucinations and improves factual accuracy."
    )

    add_section(pdf, "5. Vector Databases and Embeddings",
        "Embeddings are dense numerical representations of text that capture semantic meaning. "
        "Similar sentences have embeddings close together in high-dimensional space.\n\n"
        "Popular embedding models: all-MiniLM-L6-v2, text-embedding-3-small (OpenAI), BGE-large.\n\n"
        "Vector databases store and index these embeddings for fast similarity search:\n"
        "  • FAISS    —  open-source, runs locally, ideal for prototyping (Meta)\n"
        "  • ChromaDB —  lightweight, developer-friendly, great for RAG\n"
        "  • Pinecone —  managed cloud service, production-scale\n"
        "  • Weaviate —  hybrid search (keyword + semantic)"
    )

    add_section(pdf, "6. AI in Industry",
        "AI is transforming every sector:\n"
        "  Healthcare  — DeepMind's AlphaFold solved protein folding; AI assists radiology diagnosis\n"
        "  Finance     — fraud detection, algorithmic trading, credit scoring\n"
        "  Automotive  — Tesla, Waymo use computer vision for autonomous driving\n"
        "  Education   — personalised learning platforms adapt to individual student gaps\n"
        "  Legal       — contract analysis, due diligence, case research automation\n\n"
        "McKinsey estimates AI could automate 30% of work hours globally by 2030."
    )

    # ── Page 3 ──────────────────────────────────────────────────────────────
    pdf.add_page()

    add_section(pdf, "7. Prompt Engineering",
        "Prompt engineering is the craft of designing inputs to LLMs to get optimal outputs.\n\n"
        "Key techniques:\n"
        "  • Zero-shot prompting  — ask directly without examples\n"
        "  • Few-shot prompting   — provide 2–5 examples before the actual query\n"
        "  • Chain-of-Thought     — instruct the model to reason step-by-step\n"
        "  • ReAct               — interleave reasoning and tool-use actions\n"
        "  • System prompts      — set persona, rules, and constraints at conversation start\n\n"
        "Good prompts are specific, structured, and include output format instructions."
    )

    add_section(pdf, "8. AI Ethics and Safety",
        "Critical considerations for responsible AI development:\n"
        "  Bias & Fairness   — models reflect training data biases; regular auditing is essential\n"
        "  Privacy           — LLMs may memorise sensitive training data; differential privacy helps\n"
        "  Hallucinations    — LLMs can confidently generate false information; RAG mitigates this\n"
        "  Job Displacement  — automation reshapes labour markets; reskilling is critical\n"
        "  AGI Safety        — Anthropic, OpenAI, and DeepMind have dedicated alignment research teams\n\n"
        "Frameworks like Constitutional AI (Anthropic) and RLHF aim to make models more aligned "
        "with human values and less likely to produce harmful outputs."
    )

    add_section(pdf, "9. Future Trends",
        "Emerging directions in AI research and industry:\n"
        "  • Multimodal AI       — models that process text, images, audio, and video together\n"
        "  • AI + Robotics       — embodied agents that can interact with the physical world\n"
        "  • On-device AI        — running LLMs locally on phones and laptops (privacy + speed)\n"
        "  • Synthetic Data      — AI-generated training data to overcome data scarcity\n"
        "  • AI Regulation       — EU AI Act, US Executive Order shaping governance frameworks\n"
        "  • Agentic Workflows   — networks of specialised AI agents completing complex multi-step tasks"
    )

    out_path = os.path.join(os.path.dirname(__file__), "sample_ai_overview.pdf")
    pdf.output(out_path)
    print(f"Sample PDF created: {out_path}")


if __name__ == "__main__":
    create_sample_pdf()
