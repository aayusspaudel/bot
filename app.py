import os
from typing import List, Dict


import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.document_loaders import WebBaseLoader


load_dotenv()
os.environ.setdefault("USER_AGENT", "HikemanduPortfolioChat/1.0")


st.set_page_config(
    page_title="Hikemandu AI | Personal Assistant",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --ink:#eef2ff;
    --muted:#98a2b8;
    --line:#263248;
    --accent:#8b5cf6;
    --cyan:#22d3ee;
}

.stApp {
    background:
        radial-gradient(circle at 82% 5%,#25204c 0,transparent 32%),
        linear-gradient(135deg,#070b14 0%,#0b1120 55%,#111827 100%);
    color:var(--ink);
    font-family:'DM Sans',sans-serif;
    min-height:100vh;
}

[data-testid="stSidebar"] {
    background:rgba(8,12,24,.88);
    border-right:1px solid var(--line);
}

[data-testid="stSidebar"] * {
    color:var(--ink);
}

h1,
h2,
h3 {
    font-family:'Space Grotesk',sans-serif;
}

.hero {
    padding:clamp(5rem,13vh,10rem) 1rem 2rem;
    max-width:900px;
}

.eyebrow {
    color:var(--cyan);
    letter-spacing:.18em;
    text-transform:uppercase;
    font-size:.72rem;
    font-weight:700;
}

.hero h1 {
    font-size:clamp(2.5rem,7vw,6rem);
    line-height:1.02;
    margin:.6rem 0 1rem;
    background:linear-gradient(90deg,#fff,#c4b5fd 55%,#67e8f9);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}

.subtitle {
    color:var(--muted);
    font-size:1.1rem;
    line-height:1.7;
    max-width:650px;
}

.badge {
    display:inline-flex;
    align-items:center;
    gap:.45rem;
    margin-top:1rem;
    border:1px solid #334155;
    border-radius:999px;
    padding:.4rem .8rem;
    color:#cbd5e1;
    background:#111827aa;
    font-size:.8rem;
}

.dot {
    width:8px;
    height:8px;
    border-radius:50%;
    background:#34d399;
    box-shadow:0 0 14px #34d399;
}

.card {
    background:linear-gradient(145deg,#121a2bdf,#0f172acc);
    border:1px solid var(--line);
    border-radius:20px;
    padding:1.15rem;
    box-shadow:0 16px 45px #0003;
}

.small {
    color:var(--muted);
    font-size:.82rem;
}

/* Floating popover trigger */
div[data-testid="stPopover"] > button {
    position:fixed;
    right:28px;
    bottom:28px;
    z-index:999999;
    width:68px;
    height:68px;
    min-height:68px;
    padding:0;
    border-radius:50%;
    border:1px solid rgba(255,255,255,.3);
    background:
        radial-gradient(circle at 30% 20%,#67e8f9 0%,transparent 25%),
        linear-gradient(135deg,#8b5cf6,#4f46e5);
    color:white;
    font-size:0;
    box-shadow:
        0 12px 35px rgba(79,70,229,.5),
        0 0 0 8px rgba(139,92,246,.1);
    transition:all .25s ease;
}

div[data-testid="stPopover"] > button::after {
    content:"💬";
    font-size:28px;
}

div[data-testid="stPopover"] > button:hover {
    transform:scale(1.08);
    border-color:#67e8f9;
    box-shadow:
        0 16px 45px rgba(34,211,238,.38),
        0 0 0 10px rgba(139,92,246,.14);
}

/* Popover */
div[data-testid="stPopoverBody"] {
    width:400px !important;
    max-width:calc(100vw - 24px) !important;
    height:620px !important;
    max-height:calc(100vh - 90px) !important;
    padding:0 !important;
    overflow:hidden !important;
    border:1px solid #334155 !important;
    border-radius:24px !important;
    background:#0b1120 !important;
    box-shadow:0 25px 80px rgba(0,0,0,.6) !important;
}

/* Header */
.chat-header {
    padding:18px 20px;
    background:
        radial-gradient(circle at 100% 0%,rgba(34,211,238,.18),transparent 38%),
        linear-gradient(135deg,#17133b,#111827);
    border-bottom:1px solid var(--line);
}

.chat-header-title {
    display:flex;
    align-items:center;
    gap:10px;
    color:#f8fafc;
    font-family:'Space Grotesk',sans-serif;
    font-size:1.05rem;
    font-weight:700;
}

.chat-header-subtitle {
    margin-top:5px;
    color:#98a2b8;
    font-size:.76rem;
}

.chat-status {
    width:10px;
    height:10px;
    border-radius:50%;
    background:#34d399;
    box-shadow:0 0 12px #34d399;
}

/* Scrollable chat area (st.container(height=...) renders this testid) */
div[data-testid="stPopoverBody"] div[data-testid="stVerticalBlockBorderWrapper"] {
    scrollbar-width:thin;
    scrollbar-color:#475569 transparent;
}

div[data-testid="stPopoverBody"] div[data-testid="stVerticalBlockBorderWrapper"]::-webkit-scrollbar {
    width:7px;
}

div[data-testid="stPopoverBody"] div[data-testid="stVerticalBlockBorderWrapper"]::-webkit-scrollbar-track {
    background:transparent;
}

div[data-testid="stPopoverBody"] div[data-testid="stVerticalBlockBorderWrapper"]::-webkit-scrollbar-thumb {
    background:#475569;
    border-radius:999px;
}

div[data-testid="stPopoverBody"] div[data-testid="stVerticalBlockBorderWrapper"]::-webkit-scrollbar-thumb:hover {
    background:#64748b;
}

/* Chat messages */
div[data-testid="stPopoverBody"] section[data-testid="stChatMessage"] {
    margin:8px 12px;
    padding:7px 10px;
    border-radius:15px;
    border:1px solid #263248;
    background:rgba(15,23,42,.82);
}

/* Chat input */
div[data-testid="stPopoverBody"] [data-testid="stChatInput"] {
    margin:0 12px 12px;
    width:calc(100% - 24px);
    border-radius:15px;
    border:1px solid #475569;
    background:#111827;
}

div[data-testid="stPopoverBody"] [data-testid="stChatInput"] textarea {
    color:#eef2ff;
}

.stButton > button {
    border-radius:12px;
    border:1px solid #334155;
    background:#151e31;
    color:#e2e8f0;
}

.stButton > button:hover {
    border-color:var(--accent);
    color:white;
}

@media (max-width:600px) {
    div[data-testid="stPopover"] > button {
        right:18px;
        bottom:18px;
        width:60px;
        height:50px;
        min-height:50px;
    }

    div[data-testid="stPopoverBody"] {
        width:calc(100vw - 24px) !important;
        height:calc(100vh - 90px) !important;
    }
}
</style>
""", unsafe_allow_html=True)


URL = "https://hikemandu.qzz.io/"


@st.cache_resource(show_spinner=False)
def get_model():
    token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")

    if not token:
        raise RuntimeError(
            "Set HUGGINGFACEHUB_API_TOKEN or HF_TOKEN in your .env file."
        )

    llm = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-Coder-32B-Instruct",
        task="text-generation",
        max_new_tokens=512,
        temperature=0.25,
    )

    return ChatHuggingFace(llm=llm)


@st.cache_data(ttl=3600, show_spinner=False)
def get_web_text():
    docs = WebBaseLoader(URL).load()
    return "\n\n".join(doc.page_content for doc in docs)


def answer(question: str, history: List[Dict[str, str]]) -> str:
    context = get_web_text()

    transcript = "\n".join(
        f"{item['role'].title()}: {item['content']}"
        for item in history[-6:]
    )

    messages = [
        SystemMessage(
            content=(
                "You are Hikemandu's website assistant. Answer using only the supplied website context. "
                "If the answer is not in the context, say that you do not know and suggest contacting Hikemandu. "
                "Be concise, friendly, professional, and use Markdown when helpful.\n\n"
                "HIKEMANDU WEBSITE CONTEXT:\n" + context
            )
        ),
        HumanMessage(
            content=(
                f"Recent conversation:\n{transcript or '(new conversation)'}\n\n"
                f"User question: {question}"
            )
        ),
    ]

    result = get_model().invoke(messages)

    return result.content if isinstance(result.content, str) else str(result.content)


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I’m Hikemandu’s assistant. Ask us about the story, "
                "vision, testimonials or anything about Hikemandu."
            ),
        }
    ]


with st.sidebar:
    st.markdown("### ✦ HIKEMANDU ASSISTANT")

    st.divider()

    if st.button("↺  New conversation", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Fresh conversation started. "
                    "What would you like to discover?"
                ),
            }
        ]
        st.rerun()


with st.popover("Chat", type="secondary", width="content"):
    st.markdown(
        """
        <div class="chat-header">
            <div class="chat-header-title">
                <span class="chat-status"></span>
                Hikemandu Assistant
            </div>
            <div class="chat-header-subtitle">
                Hikemandu assistant · Ask anything
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Real scrollable container (fixes the long-conversation scroll issue).
    # st.container(height=...) produces an actual scrollable DOM element,
    # unlike the previous raw-HTML div which never wrapped the messages.
    chat_box = st.container(height=450)

    for message in st.session_state.messages:
        with chat_box:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    if prompt := st.chat_input(
        "Ask about Hikemandu...",
        key="portfolio_chat_input",
    ):
        st.session_state.messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        with chat_box:
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                try:
                    with st.spinner("Analyzing query..."):
                        response = answer(
                            prompt,
                            st.session_state.messages[:-1],
                        )

                    st.markdown(response)

                except Exception as exc:
                    response = (
                        "I couldn’t connect right now. Check your "
                        "Hugging Face token and try again."
                    )

                    st.error(
                        f"{response}\n\nTechnical detail: {exc}"
                    )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response,
            }
        )