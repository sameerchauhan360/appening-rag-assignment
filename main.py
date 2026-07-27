import re
import uuid

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from langchain.messages import HumanMessage

from graph import workflow
from schema import ChatRequest, ChatResponse, ContextChunk

app = FastAPI(title="RAG Chatbot")


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        input_state = {"query": request.query}

        final_state = await workflow.ainvoke(input_state, config=config)

        chunks = []
        for chunk_text in final_state["retrieved_docs"]:
            pattern = r"^\[Source: Page (\d+(?:\.\d+)?)\]\n(.*)$"

            match = re.match(pattern, chunk_text, re.DOTALL)
            page = 0
            page_content = chunk_text
            if match:
                page = float(match.group(1))
                page_content = match.group(2)
            chunks.append(ContextChunk(page=page, content=page_content))

        return ChatResponse(
            answer=final_state["response"],
            retrieved_context=chunks,
            confidence_score=final_state["confidence_score"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/chat")
async def main(websocket: WebSocket):
    await websocket.accept()

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    try:
        while True:
            req_json = await websocket.receive_json()
            query = req_json.get("query")

            if req_json.get("thread_id"):
                config["configurable"]["thread_id"] = req_json.get("thread_id")
            input_state = {"query": query, "messages": [HumanMessage(content=query)]}

            retrieved_chunks = ""

            async for event in workflow.astream_events(
                input_state, config=config, version="v2"
            ):
                kind = event["event"]
                name = event["name"]

                if kind == "on_chat_model_stream":
                    content = event["data"]["chunk"].content
                    if content:
                        await websocket.send_text(content)
                elif kind == "on_chain_end" and name == "retrieve":
                    retrieved_chunks = event["data"]["output"].get("retrieved_docs", [])
                elif kind == "on_chain_end" and name == "evaluate_response":
                    confidence_score = event["data"]["output"].get(
                        "confidence_score", 0.0
                    )
            await websocket.send_json(
                {"event": "done", "chunks": retrieved_chunks, "score": confidence_score}
            )
    except WebSocketDisconnect:
        print("websocket client disconnected.")
    except Exception as e:
        await websocket.send_text(f"Error: {e}")


# if __name__ == "__main__":
#     asyncio.run(main())
