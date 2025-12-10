from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse  
from dotenv import load_dotenv
import os
from openai import OpenAI
import re
import asyncio
from fastapi import HTTPException
load_dotenv()

# Cargar claves
CHAT_KEY = os.getenv("OPENAI_API_KEY")
ASSISTANT_ID = os.getenv("ASSISTANT_DEV_2")

client = OpenAI(api_key=CHAT_KEY)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

async def create_thread():
    thread = client.beta.threads.create()
    return thread.id

async def stream_assistant_response(user_message, thread_id):
    print(f"📨 Enviando mensaje del usuario: {user_message}")
    print(f"🧵 Usando thread ID: {thread_id}")
    print(f"🤖 Assistant ID: {ASSISTANT_ID}")

    client.beta.threads.messages.create(
        thread_id=thread_id,
        role="user",
        content=user_message
    )

    try:
        stream = client.beta.threads.runs.stream(
            assistant_id=ASSISTANT_ID,
            thread_id=thread_id,
        )

        yield "event: start\ndata: Iniciando respuesta...\n\n"
        await asyncio.sleep(0)

        buffer = ""
        with stream as run_stream:
            print("🚀 Comenzó stream de OpenAI")

            for text in run_stream.text_deltas:
                print(f"🔹 Text delta recibido: {repr(text)}")  # Log de cada token recibido
                token = re.sub(r'【.*?】', '', text)
                buffer += token

                if len(buffer) >= 20 or "\n" in token:
                    print(f"📤 Enviando chunk: {buffer}")
                    yield f"data: {buffer}\n\n"
                    buffer = ""
                    await asyncio.sleep(0)

            if buffer.strip():
                print(f"📤 Enviando último chunk: {buffer}")
                yield f"data: {buffer}\n\n"
                await asyncio.sleep(0)

        print("✅ Stream completado")
        yield "event: end\ndata: [[END]]\n\n"

    except Exception as e:
        print(f"❌ Error en stream: {str(e)}")
        yield f"event: error\ndata: {str(e)}\n\n"

    finally:
        yield "event: end\ndata: [[END]]\n\n"

@app.get("/message")
async def add_message(message, thread_id):
    return StreamingResponse(stream_assistant_response(message, thread_id), media_type="text/event-stream")

# create endpoint to generate a thread
@app.get("/thread")
async def create_thread_endpoint():
    thread_id = await create_thread()
    return {"thread_id": thread_id}

@app.get("/thread/{thread_id}/messages")
async def get_thread_messages(thread_id: str):
    try:
        all_messages = []
        cursor = None

        # Paginación para traer todos los mensajes
        while True:
            page = client.beta.threads.messages.list(
                thread_id=thread_id,
                limit=100,
                order="asc",   # más antiguos primero
                after=cursor
            )

            data = getattr(page, "data", []) or []
            if not data:
                break

            all_messages.extend(data)

            if not getattr(page, "has_more", False):
                break

            cursor = data[-1].id

        # Emparejar mensajes
        conversations = []
        pending_user_msg = None

        for msg in all_messages:
            role = getattr(msg, "role", "")
            parts = getattr(msg, "content", []) or []
            texts = []
            for p in parts:
                if getattr(p, "type", None) == "text" and getattr(p, "text", None):
                    texts.append(getattr(p.text, "value", "") or "")
            content = "".join(texts).strip()

            if role == "user":
                # Si ya había un user pendiente sin respuesta, lo guardamos igual con bot vacío
                if pending_user_msg:
                    conversations.append({
                        "userMessage": pending_user_msg,
                        "botResponse": "",
                        "thinking": True  # el bot aún no respondió
                    })
                pending_user_msg = content

            elif role == "assistant":
                if pending_user_msg:
                    conversations.append({
                        "userMessage": pending_user_msg,
                        "botResponse": content,
                        "thinking": False
                    })
                    pending_user_msg = None
                else:
                    # Mensaje del bot sin user antes (puede pasar en threads reanudados)
                    conversations.append({
                        "userMessage": "",
                        "botResponse": content,
                        "thinking": False
                    })

        # Si quedó un user sin respuesta
        if pending_user_msg:
            conversations.append({
                "userMessage": pending_user_msg,
                "botResponse": "",
                "thinking": True
            })

        return {"messages": conversations}

    except Exception as e:
        print("Error al listar mensajes:", e)
        raise HTTPException(status_code=500, detail="No se pudieron obtener los mensajes del thread.")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))  # Render establece PORT
    uvicorn.run("main:app", host="0.0.0.0", port=port)