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

# ---------- Question Generators ----------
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

async def generate_open(day: int, candidate: Candidate) -> str:
    day_data = DAYS.get(day, {})
    title = day_data.get('title', f'Day {day}')
    objectives = day_data.get('objectives', [])
    tools = day_data.get('tools', [])
    
    prompt = f"""Create a scenario-based PROBLEM-SOLVING question.

Topic: {title}
Concepts: {', '.join(objectives[:3])}
Tools: {', '.join(tools[:3])}

Candidate: {candidate.member.jobRole} with {candidate.member.yearsExperience} years experience

Make it practical. Return ONLY the question."""
    
    response = await groq_request(prompt, temperature=0.9)
    if response and len(response) > 20:
        return response
    
    return f"How would you apply {title} to solve a real-world problem?"

async def get_question(day: int, candidate: Candidate, idx: int) -> Dict:
    if idx % 2 == 0:
        mcq = await generate_mcq(day, candidate)
        return {
            "type": "mcq",
            "display": f"{mcq['question']}\n\n{mcq['options'][0]}\n{mcq['options'][1]}\n{mcq['options'][2]}\n{mcq['options'][3]}",
            "data": mcq
        }
    else:
        question = await generate_open(day, candidate)
        return {
            "type": "open",
            "display": question,
            "data": question
        }

# ---------- Evaluators ----------
async def eval_mcq(data: Dict, answer: str) -> Dict:
    correct = data.get('correct', 'A').upper()
    user = answer.strip().upper()
    
    if user == correct:
        return {"score": 10, "feedback": "✅ Correct! " + data.get('explanation', ''), "followup": "none"}
    
    for opt in data.get('options', []):
        if opt.lower() == answer.lower() and opt.startswith(correct + ')'):
            return {"score": 10, "feedback": "✅ Correct! " + data.get('explanation', ''), "followup": "none"}
    
    return {"score": 0, "feedback": f"❌ Incorrect. Answer: {correct}. {data.get('explanation', '')}", "followup": "none"}

async def eval_open(question: str, answer: str) -> Dict:
    prompt = f"""Evaluate this answer.

Question: {question}
Answer: {answer}

Return JSON: {{"score": 0-10, "feedback": "brief", "followup": "follow-up or 'none'"}}"""
    
    response = await groq_request(prompt, temperature=0.2)
    if response:
        try:
            clean = response.replace('```json', '').replace('```', '').strip()
            return json.loads(clean)
        except:
            pass
    
    # Fallback
    words = len(answer.split())
    if words >= 40:
        return {"score": 7, "feedback": "Good", "followup": "none"}
    elif words >= 20:
        return {"score": 5, "feedback": "Could be more detailed", "followup": "Can you elaborate?"}
    else:
        return {"score": 2, "feedback": "Too brief", "followup": "Please provide more detail."}

# ---------- Helpers ----------
def get_days(used: List[int]) -> List[int]:
    all_days = list(range(1, 32))
    available = [d for d in all_days if d not in used]
    random.shuffle(available)
    if len(available) >= 10:
        return available[:10]
    return [7, 8, 10, 12, 16, 22, 23, 28, 31, 1]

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
QUESTIONS_PER_ROUND = 10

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
            
            # If waiting for follow-up
            if s["waiting"]:
                s["waiting"] = False
                s["answered"] += 1
                s["idx"] += 1
                
                # Check round complete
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
                        feedback=result
                    )
                
                # Ask next question
                if s["idx"] < QUESTIONS_PER_ROUND:
                    day = s["days"][s["idx"]]
                    q = await get_question(day, s["candidate"], s["idx"])
                    s["questions"][s["idx"]] = q
                    s["history"].append({"role": "assistant", "content": q["display"]})
                    return InterviewResponse(reply=q["display"], done=False, feedback=None)
            
            # Evaluate answer
            else:
                idx = s["idx"]
                if idx < QUESTIONS_PER_ROUND:
                    q = s["questions"][idx]
                    if not q:
                        day = s["days"][idx]
                        q = await get_question(day, s["candidate"], idx)
                        s["questions"][idx] = q
                    
                    if q["type"] == "mcq":
                        result = await eval_mcq(q["data"], msg)
                        score = result["score"]
                        s["scores"].append(score)
                        s["history"].append({"role": "assistant", "content": result["feedback"]})
                        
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
                                feedback=final
                            )
                        
                        if s["idx"] < QUESTIONS_PER_ROUND:
                            day = s["days"][s["idx"]]
                            next_q = await get_question(day, s["candidate"], s["idx"])
                            s["questions"][s["idx"]] = next_q
                            s["history"].append({"role": "assistant", "content": next_q["display"]})
                            return InterviewResponse(reply=next_q["display"], done=False, feedback=None)
                    else:
                        # open-ended
                        result = await eval_open(q["data"], msg)
                        score = result["score"]
                        s["scores"].append(score)
                        
                        if score >= 6:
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
                                    feedback=final
                                )
                            
                            if s["idx"] < QUESTIONS_PER_ROUND:
                                day = s["days"][s["idx"]]
                                next_q = await get_question(day, s["candidate"], s["idx"])
                                s["questions"][s["idx"]] = next_q
                                s["history"].append({"role": "assistant", "content": next_q["display"]})
                                return InterviewResponse(reply=next_q["display"], done=False, feedback=None)
                        else:
                            followup = result.get("followup", "Can you provide more detail?")
                            s["waiting"] = True
                            s["history"].append({"role": "assistant", "content": followup})
                            return InterviewResponse(reply=followup, done=False, feedback=None)
        
        # Ask first question
        if s["idx"] == 0 and s["answered"] == 0:
            day = s["days"][0]
            q = await get_question(day, s["candidate"], 0)
            s["questions"][0] = q
            s["history"].append({"role": "assistant", "content": q["display"]})
            return InterviewResponse(reply=q["display"], done=False, feedback=None)
        
        # Resume
        idx = s["idx"]
        if idx < QUESTIONS_PER_ROUND:
            if not s["questions"][idx]:
                day = s["days"][idx]
                s["questions"][idx] = await get_question(day, s["candidate"], idx)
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