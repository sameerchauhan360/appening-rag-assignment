import asyncio
import json
import websockets


async def chat_client():
    uri = "ws://127.0.0.1:8000/chat"

    print(f"Connecting to {uri}...")
    try:
        async with websockets.connect(uri) as websocket:
            while True:
                query = await asyncio.to_thread(input, "\nYou: ")
                if query.lower() in ["exit", "quit"]:
                    print("Goodbye!")
                    break

                if not query.strip():
                    continue

                payload = {"query": query}
                await websocket.send(json.dumps(payload))

                print("Bot: ", end="", flush=True)
                while True:
                    message = await websocket.recv()

                    try:
                        data = json.loads(message)
                        if isinstance(data, dict):
                            event = data.get("event")
                            if event == "done":
                                chunks = data.get("chunks", "")
                                score = data.get("score", 0.0)
                                if chunks:
                                    print("\n\n[Retrieved Context Chunks]:")
                                    print(chunks)
                                    print("=" * 50)
                                    print(f"Confidence Score: {score:.2f}")
                                else:
                                    print(
                                        "\n\n[No database retrieval occurred for this query.]"
                                    )
                                break

                    except json.JSONDecodeError:
                        print(message, end="", flush=True)

    except websockets.exceptions.ConnectionClosed:
        print("\nConnection closed by server.")
    except Exception as e:
        print(f"\nError: {e}")


if __name__ == "__main__":
    try:
        asyncio.run(chat_client())
    except KeyboardInterrupt:
        print("\nDisconnected. Goodbye!")
