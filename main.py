import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import httpx
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="AI Interview Agent")

# ---------- Serve Web Interface ----------
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/ui")
async def serve_ui():
    return FileResponse("static/index.html")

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

# ---------- Core Interview Functions ----------
async def generate_question(day: int, candidate: Candidate) -> str:
    """Generate an interview question based on the day and candidate profile."""
    day_data = DAYS_LOOKUP.get(day)
    if not day_data:
        return "Can you describe what you learned in this cohort?"
    
    objectives = day_data.get("objectives", [])
    tools = day_data.get("tools", [])
    title = day_data.get("title", f"Day {day}")
    
    prompt = f"""
You are an AI interviewer conducting a technical interview.

Generate a technical interview question for Day {day}: {title}.

Learning Objectives: {objectives}
Tools Used: {tools}

Candidate Profile:
- Role: {candidate.member.jobRole}
- Experience: {candidate.member.yearsExperience} years
- Education: {candidate.member.education}

The question should be:
- Clear and open-ended
- Test understanding of core concepts
- Appropriate for the candidate's experience level

Return ONLY the question text, nothing else.
"""
    try:
        response = await call_llm([{"role": "user", "content": prompt}], temperature=0.8)
        return response
    except Exception as e:
        print(f"Error generating question: {e}")
        return f"Can you explain the key concepts you learned from Day {day}: {title}?"

async def evaluate_answer(question: str, answer: str) -> str:
    """Evaluate if the answer is sufficient or needs follow-up."""
    prompt = f"""
You are evaluating a candidate's answer in a technical interview.

Question: {question}
Candidate's Answer: {answer}

Evaluate the answer quality. If the answer is sufficient (shows good understanding), reply with exactly "SUFFICIENT".
If the answer needs more depth, generate a specific follow-up question to probe deeper.
The follow-up should be a natural continuation of the conversation.

Return ONLY "SUFFICIENT" OR a single follow-up question text.
"""
    try:
        response = await call_llm([{"role": "user", "content": prompt}], temperature=0.5)
        return response.strip()
    except Exception as e:
        print(f"Error evaluating answer: {e}")
        return "SUFFICIENT"

async def generate_feedback(history: List[Dict[str, str]]) -> Dict[str, Any]:
    """Generate structured feedback from the interview transcript."""
    transcript = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history])
    
    prompt = f"""
Based on the following interview transcript, provide structured feedback in JSON format.

Transcript:
{transcript}

Return ONLY JSON with this exact structure:
{{
    "summary": "Overall summary of the candidate's performance",
    "strengths": ["Strength 1", "Strength 2", "Strength 3"],
    "gaps": ["Gap 1", "Gap 2", "Gap 3"],
    "next": ["Recommendation 1", "Recommendation 2", "Recommendation 3"]
}}
"""
    try:
        response = await call_llm([{"role": "user", "content": prompt}], temperature=0.3)
        return json.loads(response)
    except Exception as e:
        print(f"Error generating feedback: {e}")
        return {
            "summary": "Candidate demonstrated understanding of core concepts.",
            "strengths": ["Clear communication", "Technical knowledge"],
            "gaps": ["Could provide more depth on some topics"],
            "next": ["Review advanced concepts", "Practice system design"]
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
            feedback = await generate_feedback(session["history"])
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