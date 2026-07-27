import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from ingest import get_retriever
from schema import State, SubQueries

load_dotenv()

llm = ChatOpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name=os.getenv("OPENAI_MODEL"),
    max_retries=10,
    temperature=0,
)


async def generate_sub_queries_node(state: State):
    query = state.query
    history = state.messages

    prompt = f"""
    You are an information retrieval assistant. 
    Your task is to analyse the user query and break it into sub queries based on the no. of question the user has asked.
    You will not expand the query.
    Do not generate unnecessary query to cover broad area.
    Do not generate more than 3 queries.
    Use the Past Conversation if present to understand the context and based on that break it into sub queries.
    If the Past Conversation is present and sub queries are vague and modify it based on it.
    Example: what is a, tell me about b. so there will be 2 sub query [what is a, what is b]

    Past Conversation
    {history}

    User Query:
    {query}

    Return the sub queries as a list.
    """
    print("Generating Sub Queries")
    res = llm.with_structured_output(SubQueries).invoke([prompt])
    return {"sub_queries": res.sub_query}


async def retrieve_docs_node(state: State):

    retriever = get_retriever()

    def run_query(query: str):
        print(query)
        return retriever.invoke(query)

    print("Retrieving docs")
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor() as pool:

        tasks = [loop.run_in_executor(pool, run_query, q) for q in state.sub_queries]
        retrieved_chunks_list = await asyncio.gather(*tasks)

    print("Depuplicating")
    all_docs = []
    seen_contents = set()
    for doc_list in retrieved_chunks_list:
        for doc in doc_list:
            if doc.page_content not in seen_contents:
                seen_contents.add(doc.page_content)

                # Format chunk with page number metadata
                page = doc.metadata.get("page", "unknown")
                formatted_chunk = f"[Source: Page {page}]\n{doc.page_content}"
                all_docs.append(formatted_chunk)
    print("Done")
    return {"retrieved_docs": all_docs}


async def generate_answer_node(state: State):
    query = state.query
    docs = state.retrieved_docs
    history = state.messages

    context_text = "\n\n".join([f"chunk {i+1}: {d}" for i, d in enumerate(docs)])

    prompt = f"""
    You are helpful, precise RAG chatbot specialized in the Agentic AI eBook.

    Rules:
    1. You much answer the User Query strictly based on the on the provided context.
    2. Do NOT use your own knowledge, assumptions, or reasoning beyond what is explicitly stated in the provided context.
    3. Every factual statement in your answer must be directly supported by the provided context.
    4. Do not mix information from outside the provided context.
    5. If the Context does not contain the any information about the user query then simply state that i dont have enough information to answer this query.
    6. Do not give any information which is not relevant to this provied context.
    7. Do not fabricate examples, explanations, numbers, or use cases that are not explicitly mentioned in the context.

    Past Conversation:
    {history}

    Context:
    {context_text}

    User Query:
    {query}

    Response Format:
    First analyse the query what the user is asking and then answer it strictly based on the provided context.
    Add inline citations to reference your point or answer like [page no. x]
    """

    print("Generating Answer")
    response = await llm.ainvoke(prompt)

    return {"response": response.content}


async def evaluation_node(state: State):

    chunks = state.retrieved_docs
    context = "\n\n".join([f"chunk {i+1}: {d}" for i, d in enumerate(chunks)])
    answer = state.response

    if not chunks or not answer:
        return {"confidence_score": 0.0}

    prompt = f"""
    You are a strict RAG grading system. Evaluate how well the Answer is supported by the Context.
    First analyse the answer and match it with the prompt chunks whether it is based on the chunk or not.
    Provide a decimal score between 0.0 and 1.0 (where 1.0 contain no hallucinations or external knowledge and 0.0 completely unsupported).
    Cut the points if the answer contain extra information which is not present in the context even if its very few.
    Return ONLY the floating-point number (e.g. 0.95). Do not write any other explanation.

    Context:
    {context}

    Answer:
    {answer}

    Response Style
    Return ONLY the floating-point number (e.g. 0.95).
    """
    score = 0.0
    try:
        print("Evaluating")
        response = await llm.ainvoke(prompt)
        score = float(response.content.strip())
    except Exception as e:
        print(e)

    return {"confidence_score": score}


builder = StateGraph(State)

builder.add_node("generate_queries", generate_sub_queries_node)
builder.add_node("retrieve", retrieve_docs_node)
builder.add_node("generate_answer", generate_answer_node)
builder.add_node("evaluate_response", evaluation_node)

builder.add_edge(START, "generate_queries")
builder.add_edge("generate_queries", "retrieve")
builder.add_edge("retrieve", "generate_answer")
builder.add_edge("generate_answer", "evaluate_response")
builder.add_edge("evaluate_response", END)

workflow = builder.compile(checkpointer=MemorySaver())

# with open('workflow.png', 'wb') as png:
#     png.write(workflow.get_graph().draw_mermaid_png())
