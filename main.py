import os
import json
import logging
import random
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import httpx
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

app = FastAPI(title="AI Interview Agent")

# ---------- Serve Static Files ----------
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/ui")
async def serve_ui():
    return FileResponse("static/index.html")

# ---------- Load Curriculum ----------
try:
    with open("curriculum.json", "r", encoding="utf-8") as f:
        CURRICULUM = json.load(f)
    DAYS = {d["day"]: d for d in CURRICULUM.get("days", [])}
    logger.info("✅ Curriculum loaded")
except Exception as e:
    logger.error(f"❌ Failed to load curriculum: {e}")
    DAYS = {}

# ---------- Rich Fallback MCQs ----------
FALLBACK_MCQ = {
    1: {
        "question": "What is the first step in setting up a Python development environment?",
        "options": ["A) Install VS Code", "B) Install Python", "C) Create a virtual environment", "D) Install Pylance"],
        "correct": "B",
        "explanation": "Python must be installed first before any IDE or extensions."
    },
    2: {
        "question": "Which tool is commonly used to run local LLMs for coding assistance?",
        "options": ["A) Ollama", "B) Docker", "C) VS Code", "D) GitHub Copilot"],
        "correct": "A",
        "explanation": "Ollama is specifically designed to run local LLMs."
    },
    3: {
        "question": "What is the purpose of the health endpoint in a FastAPI backend?",
        "options": ["A) To check if the API is running", "B) To authenticate users", "C) To return HTML", "D) To connect to a database"],
        "correct": "A",
        "explanation": "A health endpoint verifies the service is alive and ready."
    },
    4: {
        "question": "Which library is commonly used to read CSV data in Python?",
        "options": ["A) Pandas", "B) NumPy", "C) SQLAlchemy", "D) FastAPI"],
        "correct": "A",
        "explanation": "Pandas provides read_csv for structured data."
    },
    5: {
        "question": "What tool would you use to extract text from a scanned PDF?",
        "options": ["A) PyPDF", "B) pdfplumber", "C) Tesseract OCR", "D) BeautifulSoup"],
        "correct": "C",
        "explanation": "Tesseract is an OCR engine that works on scanned images."
    },
    6: {
        "question": "Why is it important to split documents into chunks when building a knowledge base?",
        "options": ["A) To reduce storage", "B) To improve retrieval accuracy", "C) To save API costs", "D) To increase speed"],
        "correct": "B",
        "explanation": "Chunking helps retrieve the most relevant portions for a query."
    },
    7: {
        "question": "What is the role of embeddings in natural language processing?",
        "options": ["A) To convert text into dense vectors", "B) To compress images", "C) To tokenize text", "D) To train models"],
        "correct": "A",
        "explanation": "Embeddings are numerical representations of text that capture semantic meaning."
    },
    8: {
        "question": "Which database is specifically designed for storing and querying vectors?",
        "options": ["A) SQLite", "B) PostgreSQL", "C) ChromaDB", "D) MongoDB"],
        "correct": "C",
        "explanation": "ChromaDB is a vector database optimized for embedding similarity search."
    },
    9: {
        "question": "What is the purpose of indexing embeddings in a vector database?",
        "options": ["A) To speed up retrieval", "B) To compress data", "C) To improve accuracy", "D) To reduce storage"],
        "correct": "A",
        "explanation": "Indexing allows fast approximate nearest neighbor searches."
    },
    10: {
        "question": "What does a retrieval and matching engine do in a RAG system?",
        "options": ["A) It fetches relevant documents for a query", "B) It generates answers", "C) It stores embeddings", "D) It tokenizes input"],
        "correct": "A",
        "explanation": "It retrieves the most relevant chunks from the knowledge base."
    },
    11: {
        "question": "What is the main advantage of RAG over fine‑tuning?",
        "options": ["A) No retraining required", "B) Better accuracy", "C) Lower cost", "D) Faster inference"],
        "correct": "A",
        "explanation": "RAG uses external knowledge without retraining the model."
    },
    12: {
        "question": "Which prompting technique involves providing a few examples in the prompt?",
        "options": ["A) Zero‑shot", "B) Few‑shot", "C) Chain‑of‑thought", "D) Role‑playing"],
        "correct": "B",
        "explanation": "Few‑shot prompting includes examples to guide the model."
    },
    13: {
        "question": "What is function calling in LLMs used for?",
        "options": ["A) To execute code", "B) To enable tool use", "C) To generate JSON", "D) To improve grammar"],
        "correct": "B",
        "explanation": "Function calling allows the model to invoke external tools."
    },
    14: {
        "question": "When is fine‑tuning more appropriate than prompt engineering?",
        "options": ["A) When you have a large dataset", "B) When you need fast response", "C) When the model is small", "D) When you have no data"],
        "correct": "A",
        "explanation": "Fine‑tuning requires a substantial labeled dataset."
    },
    15: {
        "question": "What is LoRA in the context of fine‑tuning?",
        "options": ["A) A parameter‑efficient fine‑tuning method", "B) A type of neural network", "C) A dataset", "D) A loss function"],
        "correct": "A",
        "explanation": "LoRA (Low‑Rank Adaptation) reduces the number of trainable parameters."
    },
    16: {
        "question": "Which HTTP method is typically used for a chat API endpoint?",
        "options": ["A) GET", "B) POST", "C) PUT", "D) DELETE"],
        "correct": "B",
        "explanation": "POST is used to send user messages to the chat endpoint."
    },
    17: {
        "question": "What framework can be used to build a chatbot frontend quickly?",
        "options": ["A) Streamlit", "B) React", "C) Angular", "D) Vue"],
        "correct": "A",
        "explanation": "Streamlit is a Python framework ideal for rapid prototyping."
    },
    18: {
        "question": "What is the benefit of streaming responses in a chatbot?",
        "options": ["A) Faster first token", "B) Better accuracy", "C) Lower cost", "D) Easier deployment"],
        "correct": "A",
        "explanation": "Streaming allows the user to see the response as it's being generated."
    },
    19: {
        "question": "Why is response formatting important in a chatbot?",
        "options": ["A) To improve readability", "B) To reduce tokens", "C) To speed up inference", "D) To enhance security"],
        "correct": "A",
        "explanation": "Well‑formatted responses are easier for users to understand."
    },
    20: {
        "question": "How can a chatbot maintain conversation context?",
        "options": ["A) By storing message history", "B) By using a static prompt", "C) By ignoring previous turns", "D) By using a lower model"],
        "correct": "A",
        "explanation": "Message history is stored to maintain context across turns."
    },
    21: {
        "question": "What is a LangChain agent?",
        "options": ["A) A reasoning loop that uses tools", "B) A type of LLM", "C) A database", "D) A frontend framework"],
        "correct": "A",
        "explanation": "LangChain agents can call external tools to accomplish tasks."
    },
    22: {
        "question": "What is multi‑agent orchestration?",
        "options": ["A) Coordinating multiple AI agents", "B) Running a single agent", "C) Training a model", "D) Deploying a service"],
        "correct": "A",
        "explanation": "It involves routing tasks between specialized agents."
    },
    23: {
        "question": "What is the Model Context Protocol (MCP)?",
        "options": ["A) A standard for tool‑calling", "B) A type of model", "C) A database", "D) A programming language"],
        "correct": "A",
        "explanation": "MCP defines a protocol for models to interact with external tools."
    },
    24: {
        "question": "What is the advantage of using agents over simple chat?",
        "options": ["A) They can perform complex tasks", "B) They are faster", "C) They use less memory", "D) They are simpler to build"],
        "correct": "A",
        "explanation": "Agents can plan and use tools to solve complex problems."
    },
    25: {
        "question": "Which metric is important for evaluating a chatbot's retrieval quality?",
        "options": ["A) Recall", "B) Latency", "C) Cost", "D) Tokens"],
        "correct": "A",
        "explanation": "Recall measures how many relevant documents are retrieved."
    },
    26: {
        "question": "How can you reduce the cost of an LLM application?",
        "options": ["A) Use smaller prompts", "B) Use a larger model", "C) Increase temperature", "D) Disable caching"],
        "correct": "A",
        "explanation": "Smaller prompts consume fewer tokens."
    },
    27: {
        "question": "What is a prompt injection attack?",
        "options": ["A) An adversarial input that overrides system prompts", "B) A type of virus", "C) A database hack", "D) A network attack"],
        "correct": "A",
        "explanation": "Prompt injection bypasses the model's safety guardrails."
    },
    28: {
        "question": "Which tool is used to containerize applications?",
        "options": ["A) Docker", "B) Kubernetes", "C) FastAPI", "D) Git"],
        "correct": "A",
        "explanation": "Docker packages applications with their dependencies."
    },
    29: {
        "question": "Why is logging important in production AI systems?",
        "options": ["A) To debug issues", "B) To increase speed", "C) To reduce cost", "D) To improve accuracy"],
        "correct": "A",
        "explanation": "Logs help identify failures and performance bottlenecks."
    },
    30: {
        "question": "What is the final step in making an AI application production‑ready?",
        "options": ["A) Comprehensive testing", "B) Adding more features", "C) Increasing model size", "D) Changing the framework"],
        "correct": "A",
        "explanation": "Thorough testing ensures reliability before launch."
    },
    31: {
        "question": "What is the capstone project in this cohort?",
        "options": ["A) A healthcare chatbot", "B) A game", "C) A calculator", "D) A blog"],
        "correct": "A",
        "explanation": "The capstone is an enterprise healthcare chatbot."
    }
}

# ---------- Models ----------
class CandidateMember(BaseModel):
    id: str
    name: str
    jobRole: str
    yearsExperience: int
    education: str
    status: str

class CandidateMission(BaseModel):
    day: int
    title: str
    passed: Optional[bool] = None
    attempts: Optional[int] = None
    skipped: Optional[bool] = None

class CandidateSignals(BaseModel):
    commitDays: int
    missionsCompleted: int
    missionsFirstTry: int

class Candidate(BaseModel):
    member: CandidateMember
    missions: List[CandidateMission]
    signals: CandidateSignals

class InterviewResponse(BaseModel):
    reply: str
    done: bool
    feedback: Optional[Dict[str, Any]] = None
    newRound: Optional[int] = None

# ---------- Global State ----------
sessions = {}

# ---------- Groq API ----------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

async def groq_request(prompt: str, temperature: float = 0.7) -> str:
    if not GROQ_API_KEY:
        logger.warning("⚠️ No API key set")
        return None
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                json={
                    "model": "llama3-70b-8192",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": 400,
                },
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        logger.error(f"❌ API error: {e}")
        return None

# ---------- MCQ Generator ----------
async def generate_mcq(day: int, candidate: Candidate) -> Dict:
    # First try to get from curriculum and API
    day_data = DAYS.get(day, {})
    title = day_data.get('title', f'Day {day}')
    objectives = day_data.get('objectives', [])
    tools = day_data.get('tools', [])

    # If we have a rich fallback for this day, use it as a base
    fallback = FALLBACK_MCQ.get(day)
    if fallback:
        # Use the fallback as a good default
        default = fallback
    else:
        # Generic fallback
        default = {
            "question": f"What is a key concept in {title}?",
            "options": ["A) Concept 1", "B) Concept 2", "C) Concept 3", "D) Concept 4"],
            "correct": "A",
            "explanation": "This is the correct concept."
        }

    # Try to generate a better question via API
    prompt = f"""Create a MULTIPLE CHOICE question for a technical interview.

Topic: {title}
Concepts: {', '.join(objectives[:3])}
Tools: {', '.join(tools[:3])}

Candidate: {candidate.member.jobRole} with {candidate.member.yearsExperience} years experience

Return ONLY JSON:
{{
    "question": "question text",
    "options": ["A) Option 1", "B) Option 2", "C) Option 3", "D) Option 4"],
    "correct": "A",
    "explanation": "brief explanation"
}}"""

    response = await groq_request(prompt, temperature=0.8)
    if response:
        try:
            clean = response.replace('```json', '').replace('```', '').strip()
            parsed = json.loads(clean)
            # Ensure we have all fields
            if all(k in parsed for k in ("question", "options", "correct", "explanation")):
                return parsed
        except Exception as e:
            logger.warning(f"Failed to parse API response: {e}")

    # API failed or returned invalid – use the fallback
    logger.info(f"Using fallback MCQ for day {day}")
    return default

# ---------- Helper Functions ----------
def get_days(used: List[int]) -> List[int]:
    all_days = list(range(1, 32))
    available = [d for d in all_days if d not in used]
    random.shuffle(available)
    if len(available) >= 8:
        return available[:8]
    return [7, 8, 10, 12, 16, 22, 23, 28]

def calc_score(scores: List[int]) -> Dict:
    if not scores:
        return {"score": 0, "summary": "No answers", "strengths": [], "gaps": [], "next": []}
    
    avg = sum(scores) / len(scores)
    pct = int((avg / 10) * 100)
    
    if pct >= 80:
        return {
            "score": pct,
            "summary": "🎉 Outstanding performance!",
            "strengths": ["Deep understanding", "Clear explanations"],
            "gaps": ["Explore advanced topics"],
            "next": ["Try system design", "Build projects"]
        }
    elif pct >= 60:
        return {
            "score": pct,
            "summary": "📊 Good performance!",
            "strengths": ["Good understanding", "Clear communication"],
            "gaps": ["Need more depth"],
            "next": ["Review advanced topics", "Practice more"]
        }
    elif pct >= 40:
        return {
            "score": pct,
            "summary": "📚 Average performance.",
            "strengths": ["Basic understanding"],
            "gaps": ["Technical gaps", "Need more depth"],
            "next": ["Revisit core concepts", "Build projects"]
        }
    else:
        return {
            "score": pct,
            "summary": "📚 Needs improvement.",
            "strengths": ["Willing to learn"],
            "gaps": ["Limited understanding", "Fundamental gaps"],
            "next": ["Start from basics", "Practice regularly"]
        }

# ---------- API Endpoint ----------
QUESTIONS_PER_ROUND = 8

@app.post("/api/interview")
async def interview(request: dict):
    try:
        sid = request.get("sessionId")
        if not sid:
            raise HTTPException(400, "sessionId required")
        
        # New session
        if sid not in sessions:
            if "candidate" not in request:
                raise HTTPException(400, "candidate required")
            
            candidate = Candidate(**request["candidate"])
            days = get_days([])
            
            sessions[sid] = {
                "candidate": candidate,
                "days": days,
                "used_days": days.copy(),
                "round": 1,
                "questions": [None] * QUESTIONS_PER_ROUND,
                "scores": [],
                "history": [],
                "idx": 0,
                "answered": 0,
                "waiting": False,
            }
            logger.info(f"🆕 Session {sid} started")
        
        s = sessions[sid]
        
        # Handle answer
        if "message" in request:
            msg = request["message"]
            s["history"].append({"role": "user", "content": msg})
            
            # If waiting for follow-up (no longer used, but keep)
            if s["waiting"]:
                s["waiting"] = False
                s["answered"] += 1
                s["idx"] += 1
                
                if s["answered"] >= QUESTIONS_PER_ROUND:
                    result = calc_score(s["scores"])
                    s["scores"] = []
                    s["answered"] = 0
                    s["idx"] = 0
                    s["round"] += 1
                    
                    new_days = get_days(s["used_days"])
                    s["used_days"].extend(new_days)
                    s["days"] = new_days
                    s["questions"] = [None] * QUESTIONS_PER_ROUND
                    
                    return InterviewResponse(
                        reply=f"🎉 Round {s['round'] - 1} complete!\n\n📊 Score: {result['score']}%\n\n{result['summary']}\n\n💪 Strengths: {', '.join(result['strengths'])}\n🔍 Gaps: {', '.join(result['gaps'])}\n📌 Next: {', '.join(result['next'])}\n\n🚀 Starting Round {s['round']}!",
                        done=False,
                        feedback=result,
                        newRound=s['round']
                    )
                
                # Ask next question
                if s["idx"] < QUESTIONS_PER_ROUND:
                    day = s["days"][s["idx"]]
                    q_data = await generate_mcq(day, s["candidate"])
                    display = f"{q_data['question']}\n\n{q_data['options'][0]}\n{q_data['options'][1]}\n{q_data['options'][2]}\n{q_data['options'][3]}"
                    s["questions"][s["idx"]] = {"type": "mcq", "display": display, "data": q_data}
                    s["history"].append({"role": "assistant", "content": display})
                    return InterviewResponse(reply=display, done=False, feedback=None)
            
            # Evaluate answer (all MCQ)
            idx = s["idx"]
            if idx < QUESTIONS_PER_ROUND:
                q = s["questions"][idx]
                if not q:
                    day = s["days"][idx]
                    q_data = await generate_mcq(day, s["candidate"])
                    display = f"{q_data['question']}\n\n{q_data['options'][0]}\n{q_data['options'][1]}\n{q_data['options'][2]}\n{q_data['options'][3]}"
                    q = {"type": "mcq", "display": display, "data": q_data}
                    s["questions"][idx] = q
                
                correct = q["data"].get('correct', 'A').upper()
                user = msg.strip().upper()
                # Check exact match or full option
                matched = False
                if user == correct:
                    matched = True
                else:
                    for opt in q["data"].get('options', []):
                        if opt.lower() == msg.lower() and opt.startswith(correct + ')'):
                            matched = True
                            break
                
                if matched:
                    score = 10
                    feedback_text = "✅ Correct! " + q["data"].get('explanation', '')
                else:
                    score = 0
                    feedback_text = f"❌ Incorrect. The correct answer was {correct}. {q['data'].get('explanation', '')}"
                
                s["scores"].append(score)
                s["history"].append({"role": "assistant", "content": feedback_text})
                
                s["answered"] += 1
                s["idx"] += 1
                
                if s["answered"] >= QUESTIONS_PER_ROUND:
                    final = calc_score(s["scores"])
                    s["scores"] = []
                    s["answered"] = 0
                    s["idx"] = 0
                    s["round"] += 1
                    
                    new_days = get_days(s["used_days"])
                    s["used_days"].extend(new_days)
                    s["days"] = new_days
                    s["questions"] = [None] * QUESTIONS_PER_ROUND
                    
                    return InterviewResponse(
                        reply=f"🎉 Round {s['round'] - 1} complete!\n\n📊 Score: {final['score']}%\n\n{final['summary']}\n\n💪 Strengths: {', '.join(final['strengths'])}\n🔍 Gaps: {', '.join(final['gaps'])}\n📌 Next: {', '.join(final['next'])}\n\n🚀 Starting Round {s['round']}!",
                        done=False,
                        feedback=final,
                        newRound=s['round']
                    )
                
                if s["idx"] < QUESTIONS_PER_ROUND:
                    day = s["days"][s["idx"]]
                    next_q_data = await generate_mcq(day, s["candidate"])
                    next_display = f"{next_q_data['question']}\n\n{next_q_data['options'][0]}\n{next_q_data['options'][1]}\n{next_q_data['options'][2]}\n{next_q_data['options'][3]}"
                    next_q = {"type": "mcq", "display": next_display, "data": next_q_data}
                    s["questions"][s["idx"]] = next_q
                    s["history"].append({"role": "assistant", "content": next_display})
                    return InterviewResponse(reply=next_display, done=False, feedback=None)
        
        # Ask first question
        if s["idx"] == 0 and s["answered"] == 0:
            day = s["days"][0]
            q_data = await generate_mcq(day, s["candidate"])
            display = f"{q_data['question']}\n\n{q_data['options'][0]}\n{q_data['options'][1]}\n{q_data['options'][2]}\n{q_data['options'][3]}"
            s["questions"][0] = {"type": "mcq", "display": display, "data": q_data}
            s["history"].append({"role": "assistant", "content": display})
            return InterviewResponse(reply=display, done=False, feedback=None)
        
        # Resume
        idx = s["idx"]
        if idx < QUESTIONS_PER_ROUND:
            if not s["questions"][idx]:
                day = s["days"][idx]
                q_data = await generate_mcq(day, s["candidate"])
                display = f"{q_data['question']}\n\n{q_data['options'][0]}\n{q_data['options'][1]}\n{q_data['options'][2]}\n{q_data['options'][3]}"
                s["questions"][idx] = {"type": "mcq", "display": display, "data": q_data}
            q = s["questions"][idx]
            s["history"].append({"role": "assistant", "content": q["display"]})
            return InterviewResponse(reply=q["display"], done=False, feedback=None)
        
        return InterviewResponse(reply="Interview complete!", done=True, feedback=None)
        
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(500, str(e))

# ---------- Health Check ----------
@app.get("/")
async def health():
    return {"status": "healthy", "message": "AI Interview Agent running"}

# ---------- Run ----------
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)