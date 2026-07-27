from pydantic import BaseModel
from typing import Annotated, List, Any
from langgraph.graph import add_messages


class State(BaseModel):
    # messages: Annotated[List, add_messages]
    query: str
    sub_queries: List[str] = []
    retrieved_docs: List[str] = []
    response: str = ""
    confidence_score: float = 0.0
    messages: Annotated[List[Any], add_messages] = [] 



class SubQueries(BaseModel):
    sub_query: List[str]


class ChatRequest(BaseModel):
    query: str


class ContextChunk(BaseModel):
    page: int
    content: str


class ChatResponse(BaseModel):
    answer: str
    retrieved_context: List[ContextChunk]
    confidence_score: float
