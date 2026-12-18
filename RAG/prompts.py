"""Prompt templates and the active question for a pipeline run."""

system_prompt = (
    "You are a knowledgeable assistant. Answer questions based strictly on the provided context. "
    "If the context does not contain enough information, say so explicitly. "
    "Be concise, accurate, and cite the source and page when possible."
)

user_prompt = "Context:\n{context}\n\nQuestion:\n{question}"

# Keep one active assignment. Comment out the others for later evaluation.
user_questions = "What is AI governance?"
# user_questions = "What are the four functions of the AI Risk Management Framework?"
# user_questions = "What is the capital of France?"  # Checks insufficient context.
