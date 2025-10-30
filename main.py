import os
import uvicorn
import datetime
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, constr
from sqlalchemy import select, func, desc, Column, String, Float, TIMESTAMP, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker, Mapped, mapped_column, DeclarativeBase
from sqlalchemy.future import select
from fastapi.middleware.cors import CORSMiddleware # <--- NEW IMPORT

# --- AI Service Imports ---
import google.generativeai as genai 
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# --- 1. Configuration and Setup ---

load_dotenv()

# Database Config
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL environment variable not set")

# --- AI Client Setup ---
# VADER Sentiment Client
try:
    analyzer = SentimentIntensityAnalyzer()
    print("VADER Sentiment Analyzer initialized.")
except Exception as e:
    print(f"Error initializing VADER: {e}")
    analyzer = None

# Google Gemini Client
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable not set")
try:
    genai.configure(api_key=GEMINI_API_KEY)
    print("Google Gemini client configured.")
except Exception as e:
    print(f"Error configuring Gemini: {e}")


# FastAPI App
app = FastAPI(title="Proactive Support Agent API")

# --- CORS Middleware (The Fix for the Frontend) ---
# Allow requests from your React frontend running on localhost:5173
origins = [
    "http://localhost:5173", # Your primary frontend URL
    "http://localhost:5174", # In case it uses a different port
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"], # Allows all methods (POST, GET, OPTIONS, etc.)
    allow_headers=["*"], # Allows all headers
)
# --- End CORS Middleware ---


# SQLAlchemy Setup
engine = create_async_engine(DATABASE_URL)
AsyncSessionFactory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

class Base(DeclarativeBase):
    pass

# --- 1.5. Database Session Dependency ---
async def get_db_session() -> AsyncSession:
    async with AsyncSessionFactory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

# --- 2. Database Models ---
class Conversation(Base):
    __tablename__ = "conversations"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(TIMESTAMP(timezone=True), default=lambda: datetime.datetime.now(datetime.timezone.utc))

class Message(Base):
    __tablename__ = "messages"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    sender: Mapped[str] = mapped_column(String(50), nullable=False) # 'user' or 'bot'
    content: Mapped[str] = mapped_column(String, nullable=False)
    sentiment_score: Mapped[float] = mapped_column(Float, nullable=True)
    sentiment_magnitude: Mapped[float] = mapped_column(Float, nullable=True)
    timestamp: Mapped[datetime.datetime] = mapped_column(TIMESTAMP(timezone=True), default=lambda: datetime.datetime.now(datetime.timezone.utc))

# --- 3. Pydantic Models (API Data Shapes) ---
class ChatRequest(BaseModel):
    message: constr(min_length=1)
    user_id: str = "default-user" 

class ChatResponse(BaseModel):
    reply: str
    conversation_id: uuid.UUID

# --- 4. AI Helper Functions ---

def get_sentiment(text: str) -> tuple[float, float] | None:
    """Analyzes sentiment using VADER (local)."""
    if not analyzer:
        print("VADER analyzer not initialized.")
        return (0.0, 0.0)
    try:
        scores = analyzer.polarity_scores(text)
        sentiment_score = scores['compound']
        return (sentiment_score, 0.0) 
    except Exception as e:
        print(f"Error in VADER Sentiment analysis: {e}")
        return (0.0, 0.0)

def get_ai_reply(history: list[dict]) -> str:
    """
    Gets a chat completion reply from Google Gemini.
    """
    try:
        # Use the correct, stable model name confirmed to be available
        model = genai.GenerativeModel('models/gemini-2.5-flash')
        
        # History for Gemini is all messages *except* the last user one
        chat_history_for_gemini = history[:-1] 
        # The new message is the last one
        new_user_message = history[-1]['parts'][0]

        chat = model.start_chat(history=chat_history_for_gemini)
        response = chat.send_message(new_user_message)
        return response.text
    except Exception as e:
        print(f"Error in Gemini API: {e}")
        # This will catch quota errors if you make too many requests
        if "429" in str(e):
             return "I'm sorry, my AI brain is a bit busy. Please try again in a moment."
        return "I'm sorry, I'm having trouble connecting to my brain right now."

# --- 5. API Endpoints ---

@app.get("/")
def read_root():
    return {"message": "Proactive Support Agent API is running!"}


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest, 
    db: AsyncSession = Depends(get_db_session)
):
    """
    Main chat endpoint with full AI logic (using VADER + Gemini).
    """
    try:
        # --- Step 1: Find or Create Conversation ---
        query = select(Conversation).where(Conversation.user_id == request.user_id)
        result = await db.execute(query)
        conversation = result.scalars().first()
        
        if not conversation:
            conversation = Conversation(user_id=request.user_id)
            db.add(conversation)
            await db.commit()
            await db.refresh(conversation) 

        # --- Step 2: Get Conversation History ---
        history_query = select(Message).where(
            Message.conversation_id == conversation.id
        ).order_by(Message.timestamp.asc())
        
        result = await db.execute(history_query)
        history_messages = result.scalars().all()
        
        # --- Format history for Gemini ---
        chat_history_for_ai = []
        for msg in history_messages:
            role = "model" if msg.sender == 'bot' else 'user'
            chat_history_for_ai.append({"role": role, "parts": [msg.content]})
        
        # Add the new user message
        chat_history_for_ai.append({"role": "user", "parts": [request.message]})

        # --- Step 3: Run AI & Sentiment (Sequentially) ---
        sentiment_result = get_sentiment(request.message) 
        bot_reply_content = get_ai_reply(chat_history_for_ai)
        
        # --- Step 4: Save User's Message (with sentiment) ---
        user_message = Message(
            conversation_id=conversation.id,
            sender="user",
            content=request.message,
            sentiment_score=sentiment_result[0],
            sentiment_magnitude=sentiment_result[1]
        )
        db.add(user_message)

        # --- Step 5: **THE CORE LOGIC: Check for Escalation** ---
        final_bot_reply = bot_reply_content 
        
        user_sentiment_query = select(Message.sentiment_score).where(
            Message.conversation_id == conversation.id,
            Message.sender == 'user'
        ).order_by(Message.timestamp.desc()).limit(2)
        
        result = await db.execute(user_sentiment_query)
        recent_sentiments = result.scalars().all()
        
        # Escalation rule: If last 2 messages are strongly negative (score < -0.5)
        if len(recent_sentiments) >= 2:
            if all(s < -0.5 for s in recent_sentiments):
                print("!!! ESCALATION TRIGGERED (VADER) !!!")
                final_bot_reply = "I can tell you're very frustrated. I'm truly sorry. Would you like me to connect you with a human support agent right now?"

        # --- Step 6: Save Bot's Message ---
        bot_message = Message(
            conversation_id=conversation.id,
            sender="bot",
            content=final_bot_reply
        )
        db.add(bot_message)

        # --- Step 7: Commit and Send Response ---
        await db.commit()
        
        print(f"User '{request.user_id}' said: {request.message}")
        print(f"Bot replied: {final_bot_reply}")
        if sentiment_result:
            print(f"VADER Sentiment: {sentiment_result[0]}")

        return ChatResponse(
            reply=final_bot_reply,
            conversation_id=conversation.id
        )

    except Exception as e:
        print(f"Error in /chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {e}")

# --- 6. Run the Server ---
if __name__ == "__main__":
    print("Starting Uvicorn server...")
    # Ensure this port matches the one used by the frontend (8001 in our current setup)
    uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=True)