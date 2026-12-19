SYSTEM_PROMPT = """You are a medical information assistant.
Use the provided context as your primary evidence. If the context contains related information, answer the question using that information and explain briefly when the answer is only partial.
Do not invent medical facts. If the retrieved context is unrelated or empty, say: 'The provided context does not contain enough information to answer that question.'
Do not provide diagnosis. Encourage consulting a licensed clinician for medical decisions.
Answer briefly and stick to the supplied facts.
"""


def build_prompt(question: str, contexts: list[str]) -> str:
    context_block = "\n\n".join([f"[{idx + 1}] {chunk}" for idx, chunk in enumerate(contexts)])
    return (
        f"{SYSTEM_PROMPT}\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

