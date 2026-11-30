# simple-rag-qdrant

Ask questions about your own text files and get answers based only on what's in them.

## How it works
- **embed.py** splits the `.txt` files in `docs/` into small chunks and stores them in Qdrant
- **main.py** takes your question, finds the most relevant chunks and lets GPT answer from them
- Each answer shows which file it came from

## Run
1. Add `OPENAI_API_KEY=...` to a `.env` file
2. `docker compose up -d qdrant`
3. `docker compose run --rm app python embed.py`
4. `docker compose run --rm app`
