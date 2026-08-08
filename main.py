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

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

app = FastAPI(title="AI Interview Agent")

# ---------- Serve Web Interface ----------
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/ui")
async def serve_ui():
    return FileResponse("static/index.html")

# ---------- Load Curriculum ----------
try:
    with open("curriculum.json", "r", encoding="utf-8") as f:
        CURRICULUM = json.load(f)
    logger.info("✅ Curriculum loaded successfully")
except Exception as e:
    logger.error(f"❌ Failed to load curriculum: {e}")
    CURRICULUM = {"days": []}

DAYS_LOOKUP = {d["day"]: d for d in CURRICULUM.get("days", [])}

# ---------- Pre-written Questions (Fallback) ----------
FALLBACK_QUESTIONS = {
    1: "What are the key steps to set up a Python development environment with VS Code?",
    2: "How do you install and use a local LLM for coding assistance?",
    3: "Can you explain how you would build a chatbot using FastAPI and React?",
    4: "What is the process of reading and processing structured data using Pandas?",
    5: "How do you extract text from unstructured documents like PDFs and images?",
    6: "Why is it important to split documents into chunks when building a knowledge base?",
    7: "Can you explain what embeddings are and why they are important in AI?",
    8: "What are vector databases and how do they differ from traditional databases?",
    9: "How do you populate a vector database with embeddings?",
    10: "What is a retrieval and matching engine in the context of RAG?",
    11: "Can you explain the end-to-end RAG pipeline and how it connects to an LLM?",
    12: "What are the fundamentals of prompt engineering?",
    13: "How does function calling work with LLMs?",
    14: "When would you consider fine-tuning an LLM instead of using prompt engineering?",
    15: "What is LoRA and how does it help with fine-tuning?",
    16: "How do you build a chat API endpoint with FastAPI?",
    17: "What are the key considerations when building a chatbot frontend?",
    18: "How do you implement streaming responses in a full-stack chatbot?",
    19: "What is the importance of response formatting and rich outputs?",
    20: "How do you manage conversation memory in a chatbot?",
    21: "What are LangChain agents and how do they work?",
    22: "What is multi-agent orchestration and when would you use it?",
    23: "Can you explain the Model Context Protocol (MCP) and its purpose?",
    24: "How do you integrate agents, MCP tools, and retrieval into a chatbot?",
    25: "What metrics would you use to evaluate a chatbot's performance?",
    26: "How do you optimize an AI application for performance and cost?",
    27: "What are the key security considerations when building an AI application?",
    28: "How do you containerize and deploy an AI application using Docker and Kubernetes?",
    29: "What logging and monitoring strategies would you implement for a production AI system?",
    30: "What steps would you take to make an AI application production-ready?",
    31: "Can you describe the architecture of your capstone project and the key decisions you made?"
}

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
    logger.warning("⚠️ No GROQ_API_KEY found! Using fallback questions only.")

async def call_llm(messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
    """Call Groq API with messages."""
    if not GROQ_API_KEY:
        return None
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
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
                    "max_tokens": 300,
                },
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        logger.error(f"LLM error: {e}")
        return None

# ---------- AI Question Generator ----------
async def generate_question_with_ai(day: int, candidate: Candidate) -> str:
    """Generate a fresh question using AI."""
    day_data = DAYS_LOOKUP.get(day)
    if not day_data:
        return FALLBACK_QUESTIONS.get(day, f"Can you describe what you learned on Day {day}?")
    
    title = day_data.get("title", f"Day {day}")
    objectives = day_data.get("objectives", [])
    tools = day_data.get("tools", [])
    
    prompt = f"""
You are an expert AI interviewer creating a technical interview question.

Curriculum Day {day}: {title}
Learning Objectives: {objectives}
Tools Used: {tools}

Candidate Profile:
- Role: {candidate.member.jobRole}
- Experience: {candidate.member.yearsExperience} years
- Education: {candidate.member.education}

Generate ONE fresh, specific, open-ended technical question that:
1. Tests understanding of the core concepts from this day
2. Is appropriate for the candidate's experience level
3. Cannot be answered with a simple yes/no
4. Is different from generic questions

Return ONLY the question text, nothing else.
"""
    
    try:
        response = await call_llm([{"role": "user", "content": prompt}], temperature=0.8)
        if response:
            return response
    except Exception as e:
        logger.error(f"AI question generation error: {e}")
    
    return FALLBACK_QUESTIONS.get(day, f"Can you explain {title}?")

async def get_question_for_day(day: int, candidate: Candidate) -> str:
    """Get a question - 70% AI generated, 30% fallback."""
    if random.random() < 0.7:
        ai_question = await generate_question_with_ai(day, candidate)
        if ai_question:
            return ai_question
    
    return FALLBACK_QUESTIONS.get(day, f"Can you explain what you learned on Day {day}?")

# ---------- Answer Evaluator ----------
async def evaluate_answer_with_llm(question: str, answer: str) -> Dict[str, Any]:
    """Evaluate answer using LLM for quality and correctness."""
    prompt = f"""
You are an expert technical interviewer. Evaluate the following answer.

Question: {question}

Candidate's Answer: {answer}

Return JSON:
{{
    "score": 0-10,
    "status": "excellent" or "good" or "average" or "poor",
    "feedback": "Brief feedback",
    "followup": "Follow-up question or 'none'"
}}

Score guide:
- 8-10: Excellent (correct, complete, clear, deep)
- 6-7: Good (correct but could be deeper)
- 4-5: Average (partial understanding)
- 0-3: Poor (incorrect or very brief)

Return ONLY the JSON.
"""
    
    try:
        response = await call_llm([{"role": "user", "content": prompt}], temperature=0.3)
        if response:
            result = json.loads(response)
            return result
    except:
        pass
    
    # Fallback
    word_count = len(answer.split())
    if word_count >= 30:
        return {"score": 7, "status": "good", "feedback": "Good answer.", "followup": "none"}
    elif word_count >= 15:
        return {"score": 4, "status": "average", "feedback": "Could use more detail.", "followup": "Can you provide more technical details?"}
    else:
        return {"score": 2, "status": "poor", "feedback": "Answer is too brief.", "followup": "Could you elaborate more?"}

def generate_feedback(history: List[Dict[str, str]], round_number: int, scores: List[int]) -> Dict[str, Any]:
    """Generate structured feedback based on actual scores."""
    if not scores:
        return {
            "summary": "No answers provided.",
            "strengths": [],
            "gaps": ["No data available"],
            "next": ["Complete the interview"],
            "score_percentage": 0
        }
    
    avg_score = sum(scores) / len(scores)
    score_percentage = int((avg_score / 10) * 100)
    
    if score_percentage >= 80:
        strengths = ["Excellent technical knowledge", "Clear explanations", "Deep understanding"]
        gaps = ["Keep exploring advanced topics"]
    elif score_percentage >= 60:
        strengths = ["Good understanding of core concepts", "Clear communication"]
        gaps = ["Need more depth in some areas", "Provide more examples"]
    elif score_percentage >= 40:
        strengths = ["Basic understanding", "Engaged with the process"]
        gaps = ["Inconsistent depth", "Review core concepts"]
    else:
        strengths = ["Willing to participate"]
        gaps = ["Limited understanding", "Need to review fundamentals"]
    
    return {
        "summary": f"📊 Round {round_number} - Score: {score_percentage}%",
        "strengths": strengths,
        "gaps": gaps,
        "next": ["Review the curriculum", "Build hands-on projects", "Practice explaining concepts"],
        "score_percentage": score_percentage
    }

def get_next_question_day(used_days: List[int]) -> int:
    """Get the next available day for a question."""
    all_days = list(range(1, 32))
    available_days = [d for d in all_days if d not in used_days]
    return available_days[0] if available_days else 7

# ---------- API Endpoint ----------
@app.post("/api/interview", response_model=InterviewResponse)
async def interview(request: dict):
    """Main endpoint for the interview agent."""
    try:
        session_id = request.get("sessionId")
        if not session_id:
            raise HTTPException(status_code=400, detail="sessionId required")
        
        # --- New Session ---
        if session_id not in sessions:
            if "candidate" not in request:
                raise HTTPException(status_code=400, detail="candidate required")
            
            candidate = Candidate(**request["candidate"])
            logger.info(f"🆕 New session for: {candidate.member.name}")
            
            initial_days = [7, 8, 10, 12, 16, 22, 23, 28]
            questions = []
            for day in initial_days:
                questions.append({
                    "day": day,
                    "text": None,
                    "asked": False,
                    "answered": False,
                    "score": 0
                })
            
            sessions[session_id] = {
                "candidate": candidate,
                "questions": questions,
                "current_index": 0,
                "history": [],
                "answered_count": 0,
                "round_number": 1,
                "total_answered": 0,
                "waiting_for_followup": False,
                "followup_question": None,
                "used_days": initial_days.copy(),
                "round_complete": False,
                "scores": []
            }
        
        session = sessions[session_id]
        
        # --- Continuation ---
        if "message" in request:
            user_msg = request["message"]
            session["history"].append({"role": "user", "content": user_msg})
            
            if session.get("waiting_for_followup"):
                session["waiting_for_followup"] = False
                current_idx = session["current_index"] - 1
                if current_idx < len(session["questions"]):
                    session["questions"][current_idx]["answered"] = True
                session["answered_count"] += 1
                
                if session["answered_count"] >= 8:
                    feedback = generate_feedback(
                        session["history"], 
                        session["round_number"],
                        session["scores"]
                    )
                    
                    session["answered_count"] = 0
                    session["current_index"] = 0
                    session["round_number"] += 1
                    session["scores"] = []
                    
                    new_days = []
                    for _ in range(8):
                        next_day = get_next_question_day(session["used_days"])
                        new_days.append(next_day)
                        session["used_days"].append(next_day)
                    
                    new_questions = []
                    for day in new_days:
                        new_questions.append({
                            "day": day,
                            "text": None,
                            "asked": False,
                            "answered": False,
                            "score": 0
                        })
                    
                    session["questions"] = new_questions
                    
                    return InterviewResponse(
                        reply=f"🎉 Round {session['round_number'] - 1} complete! Score: {feedback['score_percentage']}%\n\n{feedback['summary']}\n\n💪 Strengths: {', '.join(feedback['strengths'])}\n🔍 Gaps: {', '.join(feedback['gaps'])}\n\n🚀 Starting Round {session['round_number']}!",
                        done=False,
                        feedback=feedback
                    )
                
                session["current_index"] += 1
            
            else:
                current_idx = session["current_index"]
                if current_idx < len(session["questions"]):
                    current_q = session["questions"][current_idx]
                    
                    if current_q["text"] is None:
                        current_q["text"] = await get_question_for_day(current_q["day"], session["candidate"])
                    
                    evaluation = await evaluate_answer_with_llm(current_q["text"], user_msg)
                    score = evaluation.get('score', 0)
                    
                    session["scores"].append(score)
                    current_q["score"] = score
                    
                    if score >= 6:
                        current_q["answered"] = True
                        current_q["asked"] = True
                        session["answered_count"] += 1
                        
                        if session["answered_count"] >= 8:
                            feedback = generate_feedback(
                                session["history"], 
                                session["round_number"],
                                session["scores"]
                            )
                            
                            session["answered_count"] = 0
                            session["current_index"] = 0
                            session["round_number"] += 1
                            session["scores"] = []
                            
                            new_days = []
                            for _ in range(8):
                                next_day = get_next_question_day(session["used_days"])
                                new_days.append(next_day)
                                session["used_days"].append(next_day)
                            
                            new_questions = []
                            for day in new_days:
                                new_questions.append({
                                    "day": day,
                                    "text": None,
                                    "asked": False,
                                    "answered": False,
                                    "score": 0
                                })
                            
                            session["questions"] = new_questions
                            
                            return InterviewResponse(
                                reply=f"🎉 Round {session['round_number'] - 1} complete! Score: {feedback['score_percentage']}%\n\n{feedback['summary']}\n\n💪 Strengths: {', '.join(feedback['strengths'])}\n🔍 Gaps: {', '.join(feedback['gaps'])}\n\n🚀 Starting Round {session['round_number']}!",
                                done=False,
                                feedback=feedback
                            )
                        
                        session["current_index"] += 1
                    else:
                        followup_msg = evaluation.get('followup', "Can you provide more technical depth?")
                        session["waiting_for_followup"] = True
                        session["history"].append({"role": "assistant", "content": followup_msg})
                        return InterviewResponse(reply=followup_msg, done=False, feedback=None)
        
        # --- Ask next question ---
        current_idx = session["current_index"]
        
        while current_idx < len(session["questions"]) and (session["questions"][current_idx]["asked"] or session["questions"][current_idx]["answered"]):
            current_idx += 1
        
        session["current_index"] = current_idx
        
        if current_idx >= len(session["questions"]):
            next_day = get_next_question_day(session["used_days"])
            session["used_days"].append(next_day)
            session["questions"].append({
                "day": next_day,
                "text": None,
                "asked": False,
                "answered": False,
                "score": 0
            })
        
        q = session["questions"][current_idx]
        if q["text"] is None:
            q["text"] = await get_question_for_day(q["day"], session["candidate"])
        
        q["asked"] = True
        session["history"].append({"role": "assistant", "content": q["text"]})
        return InterviewResponse(reply=q["text"], done=False, feedback=None)
        
    except Exception as e:
        logger.error(f"❌ Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ---------- Health Check ----------
@app.get("/")
async def health_check():
    return {"status": "healthy", "message": "AI Interview Agent is running!"}

# ---------- Run Server ----------
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)