from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
import json
import re
import logging
import os

# shared RAG pieces live in query.py -> the ChromaDB and Anthropic clients are created once there
# and reused across all requests (importing query.py also loads the .env file)
from src.query import anthropic_client, retrieve, build_system_prompt, MODEL, MAX_TOKENS, N_RESULTS
from src import metrics
from src.rate_limit import RateLimited, RateLimiter, client_ip

# app log level (e.g. LOG_LEVEL=DEBUG shows the raw X-Forwarded-For header) -> uvicorn's own logs are separate
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING").upper())

@asynccontextmanager
async def lifespan(app):
    """
    Startup: run one throwaway retrieval so the first real question doesn't pay
    for loading the embedding model (~6 s on a fresh Cloud Run instance).
    uvicorn runs this before it opens the port -> no request can arrive mid-warm-up.
    No Claude call.
    """
    start = metrics.now()
    retrieve("warm up")
    metrics.log_event("warmup", warmup_ms=metrics.ms_since(start))
    yield

# initialize FastAPI app -> FastAPI handles routing, request parsing, and response serialization
app = FastAPI(lifespan=lifespan)

# serve files from the static/ folder at the /static URL path
# allows index.html to load CSS, JS, and other assets
app.mount("/static", StaticFiles(directory="static"), name="static")

# limits only the question endpoints (/query and /stream), not the page or static files
rate_limiter = RateLimiter.from_env()

@app.exception_handler(RateLimited)
def rate_limited_handler(request, exc):
    """Over a limit -> 429 with a friendly message the UI shows in Clio's reply spot."""
    return JSONResponse(
        status_code=429,
        content={"error": "rate_limited", "message": exc.message},
        headers={"Retry-After": str(exc.retry_after)},
    )

# cap how much conversation history is sent to Claude and back
# -> keeps prompts (and cost) from growing without limit in long conversations
MAX_HISTORY_MESSAGES = 20  # 10 question/answer exchanges

# pydantic models to define the shape of request and response JSON
# FastAPI will automatically validate incoming requests against these models

class Message(BaseModel):
    """A single message in the conversation - either from the user or Clio."""
    # only roles the Claude API accepts in messages -> anything else is rejected with a 422
    role: Literal["user", "assistant"]
    content: str

class QueryRequest(BaseModel):
    """What the frontend sends -> a single question string"""
    question: str
    history: list[Message] = []

class CitedSource(BaseModel):
    """A source to show under the answer, with the number the answer cites it by."""
    number: int
    source: str

class QueryResponse(BaseModel):
    """What we send back -> the generated answer and list of source file paths"""
    answer: str
    sources: list[str]
    # the sources the answer actually cites (all of them if it cites none) -> what the UI shows
    cited_sources: list[CitedSource]
    history: list[Message]

def trim_history(history):
    """Keep only the most recent messages, making sure the conversation still starts with a user message."""
    trimmed = history[-MAX_HISTORY_MESSAGES:]
    while trimmed and trimmed[0].role != "user":
        trimmed = trimmed[1:]
    return trimmed

def build_search_query(question, history):
    """
    Combine the last user message from history with the current question
    so retrieval is grounded in the conversation context
    (e.g. "Who founded it?" after a question about the Tang dynasty).
    """
    last_user_message = next(
        (m.content for m in reversed(history) if m.role == "user"),
        ""
    )
    return f"{last_user_message} {question}".strip()

def prepare(request):
    """
    Steps shared by both endpoints, before generation.

    1. Trim the conversation history
    2. Build a context-aware search query using conversation history
    3. Retrieve labeled chunks from ChromaDB
    4. Build the system prompt and the messages array for Claude

    Returns (history, sources, system_prompt, messages, retrieval_ms).
    """
    history = trim_history(request.history)
    retrieval_start = metrics.now()
    context, sources = retrieve(build_search_query(request.question, history))
    retrieval_ms = metrics.ms_since(retrieval_start)

    # the system prompt holds the instructions and retrieved context,
    # so the messages array stays a clean record of the conversation
    system_prompt = build_system_prompt(context)

    # passing the history gives Claude memory of the conversation, then append the new question
    messages = [m.model_dump() for m in history]
    messages.append({"role": "user", "content": request.question})

    return history, sources, system_prompt, messages, retrieval_ms

# the same citation forms the UI turns into badges: [3], [1][2], [1, 2]
CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

def cited_sources(answer, sources):
    """
    The sources the answer cites, keeping their numbers so chips match the inline [n].
    sources[0] is [1]. Numbers outside the list are ignored.
    If the answer cites nothing valid (the model skipped the instruction), every source is returned.
    """
    cited = {
        int(number)
        for group in CITATION_PATTERN.findall(answer)
        for number in group.split(",")
    }
    numbers = sorted(n for n in cited if 1 <= n <= len(sources)) or range(1, len(sources) + 1)
    return [{"number": n, "source": sources[n - 1]} for n in numbers]

def build_updated_history(history, question, answer):
    """Append the new exchange -> returned to the frontend and sent back on the next request."""
    # model_dump() converts Message objects to dicts -> json.dumps can't serialize pydantic models
    return [m.model_dump() for m in history] + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer}
    ]

@app.get("/")
def root():
    """Serve the main HTML page when the user visits the root URL"""
    return FileResponse("static/index.html")

@app.post("/query")
def query(request: QueryRequest, http_request: Request):
    """
    Non-streaming RAG endpoint -> returns the full answer in one response.
    The web UI uses /stream; this is handy for scripts and curl.
    """
    # checked here, after the body is validated -> malformed requests don't use up the quota
    rate_limiter.check(client_ip(http_request))
    # timing starts after the rate-limit check -> rejected requests aren't measured
    start = metrics.now()
    history, sources, system_prompt, messages, retrieval_ms = prepare(request)

    # call Claude Haiku with the system prompt and conversation history
    response = anthropic_client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=system_prompt,
        messages=messages
    )

    answer = response.content[0].text

    # no streaming here -> the whole answer arrives at once, so there is no time to first token
    metrics.log_question_metrics(
        endpoint="/query", model=MODEL, k=N_RESULTS,
        ttft_ms=None, retrieval_ms=retrieval_ms, model_ttft_ms=None,
        total_ms=metrics.ms_since(start), usage=response.usage,
    )

    # return the answer, sources, and updated history to the frontend
    return QueryResponse(
        answer=answer,
        sources=sources,
        cited_sources=cited_sources(answer, sources),
        history=build_updated_history(history, request.question, answer)
    )

# a plain def (not async def) so FastAPI runs it in a worker thread
# -> the blocking ChromaDB query doesn't stall other requests
@app.post("/stream")
def stream(request: QueryRequest, http_request: Request):
    """
    Streaming RAG endpoint -> sends response tokens as they are generated
    instead of waiting for the full response.
    """
    rate_limiter.check(client_ip(http_request))
    # timing starts after the rate-limit check -> rejected requests aren't measured
    start = metrics.now()
    history, sources, system_prompt, messages, retrieval_ms = prepare(request)

    # generator function that yields tokens as they arrive from Claude
    def generate():
        full_answer = ""
        ttft_ms = model_ttft_ms = None

        model_start = metrics.now()
        with anthropic_client.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=system_prompt,
            messages=messages
        ) as stream:
            for text in stream.text_stream:
                if model_ttft_ms is None:
                    # first text delta -> measured just before it is sent to the browser
                    first_text = metrics.now()
                    model_ttft_ms = metrics.ms_since(model_start, first_text)
                    ttft_ms = metrics.ms_since(start, first_text)
                full_answer += text
                yield f"data: {json.dumps({'type': 'token', 'text': text})}\n\n"
            usage = stream.get_final_message().usage

        # after streaming completes, send sources and updated history
        updated_history = build_updated_history(history, request.question, full_answer)
        yield f"data: {json.dumps({'type': 'done', 'sources': sources, 'cited_sources': cited_sources(full_answer, sources), 'history': updated_history})}\n\n"

        metrics.log_question_metrics(
            endpoint="/stream", model=MODEL, k=N_RESULTS,
            ttft_ms=ttft_ms, retrieval_ms=retrieval_ms, model_ttft_ms=model_ttft_ms,
            total_ms=metrics.ms_since(start), usage=usage,
        )

    return StreamingResponse(generate(), media_type="text/event-stream")
