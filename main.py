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
    newRound: Optional[int] = None   # <-- new field for round advancement

# ---------- Global State ----------
sessions = {}

# ---------- Groq API ----------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

async def groq_request(prompt: str, temperature: float = 0.7) -> str:
    if not GROQ_API_KEY:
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
    day_data = DAYS.get(day, {})
    title = day_data.get('title', f'Day {day}')
    objectives = day_data.get('objectives', [])
    tools = day_data.get('tools', [])
    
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
            return json.loads(clean)
        except:
            pass
    
    # Fallback
    return {
        "question": f"What is a key concept in {title}?",
        "options": ["A) Concept 1", "B) Concept 2", "C) Concept 3", "D) Concept 4"],
        "correct": "A",
        "explanation": "This is the correct concept."
    }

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
QUESTIONS_PER_ROUND = 8   # <-- changed from 10 to 8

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
            
            # If waiting for follow-up (we no longer use follow-ups, but keep for safety)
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
                        newRound=s['round']   # <-- send new round
                    )
                
                # Ask next question
                if s["idx"] < QUESTIONS_PER_ROUND:
                    day = s["days"][s["idx"]]
                    q = await generate_mcq(day, s["candidate"])
                    display = f"{q['question']}\n\n{q['options'][0]}\n{q['options'][1]}\n{q['options'][2]}\n{q['options'][3]}"
                    s["questions"][s["idx"]] = {"type": "mcq", "display": display, "data": q}
                    s["history"].append({"role": "assistant", "content": display})
                    return InterviewResponse(reply=display, done=False, feedback=None)
            
            # Evaluate answer (all questions are MCQ now)
            idx = s["idx"]
            if idx < QUESTIONS_PER_ROUND:
                q = s["questions"][idx]
                if not q:
                    day = s["days"][idx]
                    q_data = await generate_mcq(day, s["candidate"])
                    display = f"{q_data['question']}\n\n{q_data['options'][0]}\n{q_data['options'][1]}\n{q_data['options'][2]}\n{q_data['options'][3]}"
                    q = {"type": "mcq", "display": display, "data": q_data}
                    s["questions"][idx] = q
                
                # Evaluate MCQ
                correct = q["data"].get('correct', 'A').upper()
                user = msg.strip().upper()
                # Check if answer matches A/B/C/D
                if user == correct:
                    score = 10
                    feedback_text = "✅ Correct! " + q["data"].get('explanation', '')
                else:
                    # Also check if user typed full option text
                    matched = False
                    for opt in q["data"].get('options', []):
                        if opt.lower() == msg.lower() and opt.startswith(correct + ')'):
                            score = 10
                            feedback_text = "✅ Correct! " + q["data"].get('explanation', '')
                            matched = True
                            break
                    if not matched:
                        score = 0
                        feedback_text = f"❌ Incorrect. The correct answer was {correct}. {q['data'].get('explanation', '')}"
                
                s["scores"].append(score)
                s["history"].append({"role": "assistant", "content": feedback_text})
                
                # Move to next question
                s["answered"] += 1
                s["idx"] += 1
                
                # Check round complete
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
                
                # Ask next question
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