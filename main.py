import os
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import httpx
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="AI Interview Agent")

# ---------- Load Curriculum ----------
with open("curriculum.json", "r", encoding="utf-8") as f:
    CURRICULUM = json.load(f)

DAYS_LOOKUP = {d["day"]: d for d in CURRICULUM["days"]}

# ---------- Pydantic Models ----------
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

# ---------- Global State ----------
sessions = {}

# ---------- LLM Client (Groq) ----------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    print("⚠️ WARNING: No GROQ_API_KEY found! Please add it to .env file.")

async def call_llm(messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
    """Call Groq API with messages."""
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "llama3-70b-8192",
                "messages": messages,
                "temperature": temperature,
            },
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()

# ---------- Pre-written questions (fallback) ----------
FALLBACK_QUESTIONS = {
    7: "Can you explain what embeddings are and why they are important in AI?",
    8: "What are vector databases and how do they differ from traditional databases?",
    10: "What is a retrieval and matching engine in the context of RAG?",
    12: "What are the fundamentals of prompt engineering?",
    16: "How do you build a chat API endpoint with FastAPI?",
    22: "What is multi-agent orchestration and when would you use it?",
    23: "Can you explain the Model Context Protocol (MCP) and its purpose?",
    31: "Can you describe the architecture of your capstone project?"
}

async def generate_question(day: int, candidate: Candidate) -> str:
    """Generate an interview question based on the day."""
    # Try to use pre-written question first
    if day in FALLBACK_QUESTIONS:
        return FALLBACK_QUESTIONS[day]
    
    day_data = DAYS_LOOKUP.get(day)
    if not day_data:
        return f"Can you describe what you learned on Day {day}?"
    
    title = day_data.get("title", f"Day {day}")
    
    prompt = f"""
You are an AI interviewer. Generate a technical interview question for Day {day}: {title}.
The candidate is a {candidate.member.jobRole} with {candidate.member.yearsExperience} years of experience.
Return ONLY the question text.
"""
    try:
        response = await call_llm([{"role": "user", "content": prompt}], temperature=0.8)
        return response
    except Exception as e:
        print(f"Error: {e}")
        return f"Can you explain the key concepts you learned from Day {day}: {title}?"

def is_answer_sufficient(answer: str) -> bool:
    """Simple check: if answer has at least 15 words, it's sufficient."""
    word_count = len(answer.split())
    if word_count >= 15:
        return True
    return False

def generate_fallback_feedback(history: List[Dict[str, str]]) -> Dict[str, Any]:
    """Generate simple feedback without LLM."""
    # Count how many answers were detailed
    detailed_answers = 0
    for msg in history:
        if msg["role"] == "user":
            if len(msg["content"].split()) >= 15:
                detailed_answers += 1
    
    total_questions = len([m for m in history if m["role"] == "assistant"])
    score = int((detailed_answers / max(total_questions, 1)) * 100)
    
    if score >= 70:
        return {
            "summary": "Strong performance! The candidate demonstrated good understanding.",
            "strengths": ["Clear explanations", "Good technical knowledge", "Confident responses"],
            "gaps": ["Could provide more specific examples"],
            "next": ["Continue with advanced topics", "Practice system design"]
        }
    elif score >= 40:
        return {
            "summary": "Moderate performance. Some topics were well understood.",
            "strengths": ["Basic understanding of core concepts"],
            "gaps": ["Need deeper technical explanations", "Some answers were brief"],
            "next": ["Review the curriculum topics", "Practice explaining concepts"]
        }
    else:
        return {
            "summary": "The interview revealed significant gaps in understanding.",
            "strengths": ["Showed willingness to learn"],
            "gaps": ["Lack of technical depth", "Uncertainty in many answers"],
            "next": ["Revisit the core modules", "Build more hands-on projects"]
        }

# ---------- API Endpoint ----------
@app.post("/api/interview", response_model=InterviewResponse)
async def interview(request: dict):
    """Main endpoint for the interview agent."""
    session_id = request.get("sessionId")
    if not session_id:
        raise HTTPException(status_code=400, detail="sessionId required")
    
    # --- New Session ---
    if session_id not in sessions:
        if "candidate" not in request:
            raise HTTPException(status_code=400, detail="candidate required for new session")
        
        candidate = Candidate(**request["candidate"])
        
        # Select 4+ days for questions
        completed_days = [m.day for m in candidate.missions if m.passed]
        selected_days = completed_days[:4]
        
        while len(selected_days) < 4:
            for d in [7, 8, 10, 12, 16, 22, 23, 31]:
                if d not in selected_days:
                    selected_days.append(d)
                    if len(selected_days) >= 4:
                        break
        
        # Build question list (8 questions)
        questions = []
        for day in selected_days:
            questions.append({"day": day, "text": None})
        
        # Add more to reach 8
        extra_days = [7, 8, 10, 12, 16, 22, 23, 31]
        while len(questions) < 8:
            for d in extra_days:
                if d not in [q["day"] for q in questions]:
                    questions.append({"day": d, "text": None})
                    if len(questions) >= 8:
                        break
        
        sessions[session_id] = {
            "candidate": candidate,
            "questions": questions,
            "current_index": 0,
            "history": [],
            "answered": 0
        }
    
    session = sessions[session_id]
    
    # --- Continuation (candidate replied) ---
    if "message" in request:
        user_msg = request["message"]
        session["history"].append({"role": "user", "content": user_msg})
        session["answered"] += 1
        
        # ALWAYS move to next question after receiving an answer
        session["current_index"] += 1
        
        # Check if interview is complete (8+ questions answered)
        if session["answered"] >= 8:
            feedback = generate_fallback_feedback(session["history"])
            return InterviewResponse(
                reply="Interview completed! Here's your structured feedback.",
                done=True,
                feedback=feedback
            )
    
    # --- Ask the next question ---
    current_idx = session["current_index"]
    
    if current_idx >= len(session["questions"]):
        # Add more questions if needed
        session["questions"].append({"day": 7, "text": None})
    
    q = session["questions"][current_idx]
    if q["text"] is None:
        q["text"] = await generate_question(q["day"], session["candidate"])
    
    session["history"].append({"role": "assistant", "content": q["text"]})
    return InterviewResponse(reply=q["text"], done=False, feedback=None)

# ---------- Health Check ----------
@app.get("/")
async def health_check():
    return {"status": "healthy", "message": "AI Interview Agent is running!"}

# ---------- Run Server ----------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)