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

# ---------- Global State ----------
sessions = {}

# ---------- API Client ----------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

async def groq_request(prompt: str, temperature: float = 0.8) -> str:
    """Make a request to Groq API."""
    if not GROQ_API_KEY:
        logger.warning("⚠️ No API key")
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

# ---------- AI Question Generator ----------
async def generate_ai_question(day: int, candidate: Candidate, round_num: int, q_type: str = "technical") -> str:
    """Generate a UNIQUE question using Groq AI."""
    
    day_data = DAYS.get(day, {})
    title = day_data.get('title', f'Day {day}')
    objectives = day_data.get('objectives', [])
    tools = day_data.get('tools', [])
    
    # Question type templates
    if q_type == "aptitude":
        prompt = f"""
You are an AI interviewer creating APTITUDE questions for a technical interview.

Topic: {title} (Day {day})
Concepts: {', '.join(objectives[:3])}

Candidate: {candidate.member.jobRole} with {candidate.member.yearsExperience} years experience

Create a UNIQUE aptitude-style question that tests:
- Problem-solving ability
- Analytical thinking
- Logical reasoning
- Application of concepts

Question types you can use:
1. "What would happen if..." (hypothetical scenario)
2. "How would you approach..." (problem-solving)
3. "What's the best way to..." (decision-making)
4. "What are the trade-offs between..." (comparison)
5. "Design a solution for..." (system design)

Make it feel like a real interview question. Be specific and practical.

Return ONLY the question text.
"""
    else:
        prompt = f"""
You are a senior technical interviewer creating UNIQUE technical questions.

Topic: Day {day}: {title}
Concepts: {', '.join(objectives[:3])}
Tools: {', '.join(tools[:3])}

Candidate: {candidate.member.jobRole} with {candidate.member.yearsExperience} years experience
Education: {candidate.member.education}

Create a UNIQUE technical question that:
- Tests REAL understanding, not memorization
- Is scenario-based and practical
- Requires critical thinking
- Is specific to this topic
- Is DIFFERENT from common interview questions

Question Styles (pick one):
1. "How would you implement..." (build something)
2. "What happens when..." (debug/problem)
3. "Design a system that..." (architecture)
4. "Compare and contrast..." (analysis)
5. "Walk me through..." (process)

Make it feel like a real job interview. Be specific and challenging.

Return ONLY the question text.
"""

    response = await groq_request(prompt, temperature=0.9)
    if response and len(response) > 20:
        return response
    
    # Emergency fallback
    return f"Can you explain how you would apply the concepts from {title} to solve a real-world problem?"

async def generate_aptitude_question(day: int, candidate: Candidate, round_num: int) -> str:
    """Generate an aptitude question."""
    return await generate_ai_question(day, candidate, round_num, "aptitude")

async def generate_technical_question(day: int, candidate: Candidate, round_num: int) -> str:
    """Generate a technical question."""
    return await generate_ai_question(day, candidate, round_num, "technical")

async def get_next_question(day: int, candidate: Candidate, round_num: int) -> str:
    """Get either a technical or aptitude question (alternating)."""
    # Alternate between technical and aptitude
    if round_num % 2 == 0:
        return await generate_aptitude_question(day, candidate, round_num)
    else:
        return await generate_technical_question(day, candidate, round_num)

# ---------- Answer Evaluator ----------
async def evaluate_response(question: str, answer: str) -> Dict[str, Any]:
    """Evaluate answer using Groq AI."""
    prompt = f"""
You are a technical interviewer. Evaluate this answer STRICTLY and FAIRLY.

Question: {question}

Answer: {answer}

Evaluate on:
1. Correctness (Is the answer technically accurate?)
2. Completeness (Did they cover the key points?)
3. Clarity (Is it well explained?)
4. Depth (Does it show real understanding?)

Return ONLY JSON:
{{
    "score": 0-10,
    "feedback": "Specific constructive feedback (2 sentences)",
    "followup": "A follow-up question or 'none'"
}}

Scoring:
- 9-10: Excellent - Correct, comprehensive, insightful
- 7-8: Good - Correct but missing some depth
- 5-6: Average - Partial understanding, some gaps
- 3-4: Below Average - Significant gaps
- 0-2: Poor - Very limited understanding

Be STRICT but FAIR. Don't inflate scores.
"""
    
    response = await groq_request(prompt, temperature=0.2)
    if response:
        try:
            clean = response.replace('```json', '').replace('```', '').strip()
            return json.loads(clean)
        except:
            pass
    
    # Fallback scoring
    words = len(answer.split())
    if words >= 40:
        return {"score": 7, "feedback": "Good length, check quality", "followup": "none"}
    elif words >= 20:
        return {"score": 5, "feedback": "Could be more detailed", "followup": "Can you elaborate?"}
    else:
        return {"score": 3, "feedback": "Too brief", "followup": "Please provide more detail"}

# ---------- Helper Functions ----------
def get_round_days(used_days: List[int]) -> List[int]:
    """Get 8 days for a round."""
    all_days = list(range(1, 32))
    available = [d for d in all_days if d not in used_days]
    random.shuffle(available)
    
    if len(available) >= 8:
        return available[:8]
    
    # If not enough days, use a fixed set
    fallback = [7, 8, 10, 12, 16, 22, 23, 28]
    return fallback[:8]

def calculate_score(scores: List[int]) -> Dict[str, Any]:
    """Calculate final score and feedback."""
    if not scores:
        return {"score": 0, "summary": "No answers provided", "strengths": [], "gaps": [], "next": []}
    
    avg = sum(scores) / len(scores)
    pct = int((avg / 10) * 100)
    
    if pct >= 80:
        return {
            "score": pct,
            "summary": "🎉 Outstanding! Excellent technical knowledge and problem-solving skills.",
            "strengths": ["Deep understanding", "Clear explanations", "Analytical thinking", "Practical knowledge"],
            "gaps": ["Advanced edge cases could be explored"],
            "next": ["Try system design problems", "Build a portfolio project"]
        }
    elif pct >= 65:
        return {
            "score": pct,
            "summary": "📊 Solid performance! Good foundation with clear communication.",
            "strengths": ["Good technical knowledge", "Clear explanations", "Problem-solving ability"],
            "gaps": ["Need more depth in some areas", "More practical examples would help"],
            "next": ["Review advanced topics", "Practice coding interviews"]
        }
    elif pct >= 45:
        return {
            "score": pct,
            "summary": "📚 Moderate performance. Some topics need more attention.",
            "strengths": ["Basic understanding", "Engaged with the material"],
            "gaps": ["Inconsistent depth", "Some technical gaps"],
            "next": ["Revisit core curriculum", "Build small projects"]
        }
    else:
        return {
            "score": pct,
            "summary": "📚 Significant improvement needed. Focus on fundamentals.",
            "strengths": ["Willingness to participate"],
            "gaps": ["Limited understanding", "Fundamental knowledge gaps"],
            "next": ["Start from basics", "Build small projects", "Join study groups"]
        }

# ---------- API Endpoint ----------
@app.post("/api/interview")
async def handle_interview(request: dict):
    """Main interview endpoint."""
    try:
        session_id = request.get("sessionId")
        if not session_id:
            raise HTTPException(400, "sessionId required")
        
        # New session
        if session_id not in sessions:
            if "candidate" not in request:
                raise HTTPException(400, "candidate required")
            
            candidate = Candidate(**request["candidate"])
            days = get_round_days([])
            
            sessions[session_id] = {
                "candidate": candidate,
                "days": days,
                "used_days": days.copy(),
                "round": 1,
                "questions": [None] * 8,
                "scores": [],
                "history": [],
                "index": 0,
                "answered": 0,
                "waiting": False
            }
            logger.info(f"🆕 Session {session_id} started")
        
        session = sessions[session_id]
        
        # Handle answer
        if "message" in request:
            answer = request["message"]
            session["history"].append({"role": "user", "content": answer})
            
            # If waiting for follow-up
            if session["waiting"]:
                session["waiting"] = False
                session["answered"] += 1
                session["index"] += 1
                
                # Check round complete
                if session["answered"] >= 8:
                    result = calculate_score(session["scores"])
                    session["scores"] = []
                    session["answered"] = 0
                    session["index"] = 0
                    session["round"] += 1
                    
                    new_days = get_round_days(session["used_days"])
                    session["used_days"].extend(new_days)
                    session["days"] = new_days
                    session["questions"] = [None] * 8
                    
                    return InterviewResponse(
                        reply=f"🎉 Round {session['round'] - 1} complete!\n\n📊 Score: {result['score']}%\n\n{result['summary']}\n\n💪 Strengths: {', '.join(result['strengths'])}\n🔍 Gaps: {', '.join(result['gaps'])}\n📌 Next: {', '.join(result['next'])}\n\n---\n\n🚀 Starting Round {session['round']} with NEW questions!",
                        done=False,
                        feedback=result
                    )
                
                # Ask next question
                q_idx = session["index"]
                if q_idx < 8:
                    day = session["days"][q_idx]
                    question = await get_next_question(day, session["candidate"], session["round"])
                    session["questions"][q_idx] = question
                    session["history"].append({"role": "assistant", "content": question})
                    return InterviewResponse(reply=question, done=False, feedback=None)
            
            # Evaluate answer
            else:
                q_idx = session["index"]
                if q_idx < 8:
                    question = session["questions"][q_idx]
                    if not question:
                        day = session["days"][q_idx]
                        question = await get_next_question(day, session["candidate"], session["round"])
                        session["questions"][q_idx] = question
                    
                    eval_result = await evaluate_response(question, answer)
                    score = eval_result.get("score", 0)
                    session["scores"].append(score)
                    
                    if score >= 6:
                        session["answered"] += 1
                        session["index"] += 1
                        
                        # Check round complete
                        if session["answered"] >= 8:
                            result = calculate_score(session["scores"])
                            session["scores"] = []
                            session["answered"] = 0
                            session["index"] = 0
                            session["round"] += 1
                            
                            new_days = get_round_days(session["used_days"])
                            session["used_days"].extend(new_days)
                            session["days"] = new_days
                            session["questions"] = [None] * 8
                            
                            return InterviewResponse(
                                reply=f"🎉 Round {session['round'] - 1} complete!\n\n📊 Score: {result['score']}%\n\n{result['summary']}\n\n💪 Strengths: {', '.join(result['strengths'])}\n🔍 Gaps: {', '.join(result['gaps'])}\n📌 Next: {', '.join(result['next'])}\n\n---\n\n🚀 Starting Round {session['round']} with NEW questions!",
                                done=False,
                                feedback=result
                            )
                        
                        # Ask next question
                        if session["index"] < 8:
                            day = session["days"][session["index"]]
                            question = await get_next_question(day, session["candidate"], session["round"])
                            session["questions"][session["index"]] = question
                            session["history"].append({"role": "assistant", "content": question})
                            return InterviewResponse(reply=question, done=False, feedback=None)
                    else:
                        # Ask follow-up
                        followup = eval_result.get("followup", "Can you provide more technical depth and specifics?")
                        session["waiting"] = True
                        session["history"].append({"role": "assistant", "content": followup})
                        return InterviewResponse(reply=followup, done=False, feedback=None)
        
        # Ask first question
        if session["index"] == 0 and session["answered"] == 0:
            day = session["days"][0]
            question = await get_next_question(day, session["candidate"], session["round"])
            session["questions"][0] = question
            session["history"].append({"role": "assistant", "content": question})
            return InterviewResponse(reply=question, done=False, feedback=None)
        
        # Resume - ask next unanswered question
        idx = session["index"]
        if idx < 8:
            if not session["questions"][idx]:
                day = session["days"][idx]
                session["questions"][idx] = await get_next_question(day, session["candidate"], session["round"])
            
            question = session["questions"][idx]
            session["history"].append({"role": "assistant", "content": question})
            return InterviewResponse(reply=question, done=False, feedback=None)
        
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