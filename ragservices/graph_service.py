import time
from utils.timer import Timer
from langchain_core.runnables import State, RunnableConfig, StreamWriter

async def retrieve(st: State) -> dict:
    timer = Timer()
    timer.start()
    try:
        result = await ...  # existing code
    finally:
        timer.end()
    print(f"Retrieval took {timer.elapsed()} seconds")
    return result

async def rerank(st: State) -> dict:
    timer = Timer()
    timer.start()
    try:
        result = await ...  # existing code
    finally:
        timer.end()
    print(f"Reranking took {timer.elapsed()} seconds")
    return result

async def generate(st: State, config: RunnableConfig, writer: StreamWriter) -> dict:
    timer = Timer()
    timer.start()
    try:
        result = await ...  # existing code
    finally:
        timer.end()
    print(f"Generation took {timer.elapsed()} seconds")
    return result
