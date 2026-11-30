import os

from dotenv import load_dotenv
from openai import OpenAI

from search import search_documents

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise SystemExit("No OPENAI_API_KEY found. Check your .env file.")

model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
if not model:
    raise SystemExit("No OPENAI_MODEL found. Check your .env file.")

client = OpenAI(api_key=api_key)

SYSTEM_PROMPT = (
    "You answer questions based on the document excerpts you are given. "
    "Only use information found in the excerpts. "
    "If the answer is not there, say that you don't know. "
    "State which file the answer comes from."
)


def answer(question):
    hits = search_documents(question, limit=5)

    context = "\n\n---\n\n".join(
        f"[{hit['source']}]\n{hit['text']}" for hit in hits
    )

    response = client.chat.completions.create(
        model=model,
        max_tokens=500,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Document excerpts:\n{context}\n\nQuestion: {question}"},
        ],
    )

    return response.choices[0].message.content, hits


def main():
    print(f"RAG running with {model}. Empty line to quit.\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not question:
            break

        reply, hits = answer(question)
        print("\nAnswer:", reply)
        print("Sources:", ", ".join(f"{h['source']} ({h['score']:.2f})" for h in hits))
        print()


if __name__ == "__main__":
    main()
