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
    logger.warning("⚠️ No GROQ_API_KEY found!")

async def call_llm(messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
    """Call Groq API with messages."""
    if not GROQ_API_KEY:
        logger.error("❌ No API key found!")
        return None
    
    try:
        logger.info(f"📤 Calling Groq API...")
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
            result = data["choices"][0]["message"]["content"].strip()
            logger.info(f"✅ API response received")
            return result
    except Exception as e:
        logger.error(f"❌ LLM error: {e}")
        return None

# ---------- AI Question Generator ----------
async def generate_ai_question(day: int, candidate: Candidate) -> str:
    """Generate a fresh, unique question using AI."""
    day_data = DAYS_LOOKUP.get(day)
    if not day_data:
        return None
    
    title = day_data.get("title", f"Day {day}")
    objectives = day_data.get("objectives", [])
    tools = day_data.get("tools", [])
    
    # Generate a random seed for uniqueness
    seed = random.randint(1, 1000)
    
    prompt = f"""
You are an expert AI interviewer. Create a UNIQUE technical interview question.

IMPORTANT: Generate a question that is DIFFERENT from any standard question.

Day {day}: {title}
Topics: {objectives}
Tools: {tools}

Candidate: {candidate.member.jobRole} with {candidate.member.yearsExperience} years experience

Requirements:
- Ask about a SPECIFIC aspect of this topic
- Make it scenario-based if possible
- Test REAL understanding, not memorization
- Make it open-ended

Return ONLY the question text, nothing else.
Seed: {seed}
"""
    
    try:
        response = await call_llm([{"role": "user", "content": prompt}], temperature=0.9)
        if response and len(response) > 10:
            return response
        return None
    except Exception as e:
        logger.error(f"❌ Question generation error: {e}")
        return None

async def get_fresh_question(day: int, candidate: Candidate, round_num: int) -> str:
    """Get a fresh question - ALWAYS use AI with round-specific variation."""
    logger.info(f"🔄 Generating NEW question for Day {day}, Round {round_num}")
    
    # Try AI first
    ai_question = await generate_ai_question(day, candidate)
    if ai_question:
        return ai_question
    
    # Emergency fallback (should rarely happen)
    return f"Round {round_num}: Can you explain the key concepts from Day {day} in detail?"

# ---------- Answer Evaluator ----------
async def evaluate_answer(question: str, answer: str) -> Dict[str, Any]:
    """Properly evaluate answer using LLM."""
    prompt = f"""
You are a technical interviewer. Evaluate this answer STRICTLY.

Question: {question}

Candidate's Answer: {answer}

Evaluate on:
1. Technical correctness (Is the information accurate?)
2. Completeness (Are key points covered?)
3. Clarity (Is it well explained?)
4. Depth (Does it show real understanding?)

Return ONLY JSON:
{{
    "score": 0-10,
    "feedback": "Brief specific feedback",
    "followup": "Follow-up question or 'none'"
}}

Score guide:
- 8-10: Excellent - Correct, complete, clear, demonstrates deep understanding
- 6-7: Good - Correct but lacks depth or completeness
- 4-5: Average - Partial understanding, some gaps
- 0-3: Poor - Incorrect or very weak understanding

Return ONLY the JSON.
"""
    
    try:
        response = await call_llm([{"role": "user", "content": prompt}], temperature=0.2)
        if response:
            # Clean response if it contains markdown
            response = response.replace('```json', '').replace('```', '').strip()
            result = json.loads(response)
            return result
    except Exception as e:
        logger.error(f"❌ Evaluation error: {e}")
    
    # Emergency fallback
    word_count = len(answer.split())
    if word_count >= 30:
        return {"score": 6, "feedback": "Good length but quality needs checking.", "followup": "none"}
    elif word_count >= 15:
        return {"score": 4, "feedback": "Could be more detailed.", "followup": "Can you provide more technical depth?"}
    else:
        return {"score": 2, "feedback": "Answer is too brief.", "followup": "Please elaborate on the technical aspects."}

def calculate_final_score(scores: List[int]) -> Dict[str, Any]:
    """Calculate final score and generate feedback."""
    if not scores:
        return {
            "score_percentage": 0,
            "summary": "No answers provided.",
            "strengths": [],
            "gaps": ["No data available"],
            "next": ["Complete the interview"]
        }
    
    avg_score = sum(scores) / len(scores)
    score_percentage = int((avg_score / 10) * 100)
    
    if score_percentage >= 80:
        return {
            "score_percentage": score_percentage,
            "summary": "🎉 Outstanding performance! Excellent technical knowledge demonstrated.",
            "strengths": ["Deep understanding", "Clear explanations", "Technical accuracy"],
            "gaps": ["Keep exploring advanced topics"],
            "next": ["Try more complex problems", "Build a portfolio project"]
        }
    elif score_percentage >= 60:
        return {
            "score_percentage": score_percentage,
            "summary": "📊 Good performance! Solid understanding of core concepts.",
            "strengths": ["Good technical knowledge", "Clear communication"],
            "gaps": ["Need more depth in some areas", "More examples would help"],
            "next": ["Review advanced topics", "Practice system design"]
        }
    elif score_percentage >= 40:
        return {
            "score_percentage": score_percentage,
            "summary": "📚 Average performance. Some topics need improvement.",
            "strengths": ["Basic understanding", "Engaged participation"],
            "gaps": ["Inconsistent depth", "Need more technical details"],
            "next": ["Review core curriculum", "Build hands-on projects"]
        }
    else:
        return {
            "score_percentage": score_percentage,
            "summary": "📚 Areas for significant improvement identified.",
            "strengths": ["Willingness to learn"],
            "gaps": ["Limited technical understanding", "Need to review fundamentals"],
            "next": ["Revisit the curriculum", "Start with basic projects", "Join study groups"]
        }

def get_next_days(used_days: List[int]) -> List[int]:
    """Get next set of days for questions."""
    all_days = list(range(1, 32))
    available = [d for d in all_days if d not in used_days]
    
    if len(available) >= 8:
        return available[:8]
    else:
        # If not enough days, use all available and then start over
        result = available.copy()
        remaining = 8 - len(result)
        result.extend([7, 8, 10, 12][:remaining])
        return result

# ---------- API Endpoint ----------
@app.post("/api/interview", response_model=InterviewResponse)
async def interview(request: dict):
    """Main endpoint for the interview agent."""
    try:
        session_id = request.get("sessionId")
        if not session_id:
            raise HTTPException(status_code=400, detail="sessionId required")
        
        logger.info(f"📨 Request for session: {session_id}")
        
        # --- New Session ---
        if session_id not in sessions:
            if "candidate" not in request:
                raise HTTPException(status_code=400, detail="candidate required")
            
            candidate = Candidate(**request["candidate"])
            logger.info(f"🆕 New session for: {candidate.member.name}")
            
            # Get initial days
            initial_days = [7, 8, 10, 12, 16, 22, 23, 28]
            
            questions = []
            for day in initial_days:
                questions.append({
                    "day": day,
                    "text": None,  # Will be generated when asked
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
                "used_days": initial_days.copy(),
                "scores": [],
                "waiting_for_followup": False
            }
            
            logger.info(f"📋 Created Round 1 with {len(questions)} questions")
        
        session = sessions[session_id]
        
        # --- Continuation (candidate replied) ---
        if "message" in request:
            user_msg = request["message"]
            session["history"].append({"role": "user", "content": user_msg})
            logger.info(f"💬 Received answer")
            
            # Handle follow-up response
            if session.get("waiting_for_followup"):
                session["waiting_for_followup"] = False
                # Mark current question as answered
                current_idx = session["current_index"] - 1
                if current_idx < len(session["questions"]):
                    session["questions"][current_idx]["answered"] = True
                session["answered_count"] += 1
                logger.info(f"✅ Follow-up answered. {session['answered_count']}/8 in this round")
                
                # Check if round complete
                if session["answered_count"] >= 8:
                    logger.info(f"🏁 Round {session['round_number']} complete!")
                    result = calculate_final_score(session["scores"])
                    
                    # Start new round
                    session["answered_count"] = 0
                    session["current_index"] = 0
                    session["scores"] = []
                    session["round_number"] += 1
                    
                    # Generate new questions for next round
                    new_days = get_next_days(session["used_days"])
                    session["used_days"].extend(new_days)
                    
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
                        reply=f"🎉 Round {session['round_number'] - 1} complete!\n\n📊 Score: {result['score_percentage']}%\n\n{result['summary']}\n\n💪 Strengths: {', '.join(result['strengths'])}\n🔍 Gaps: {', '.join(result['gaps'])}\n📌 Next: {', '.join(result['next'])}\n\n---\n\n🚀 Starting Round {session['round_number']} with NEW questions!",
                        done=False,
                        feedback=result
                    )
                
                session["current_index"] += 1
            
            # Handle regular answer
            else:
                current_idx = session["current_index"]
                if current_idx < len(session["questions"]):
                    current_q = session["questions"][current_idx]
                    
                    # Generate question if not already done
                    if current_q["text"] is None:
                        current_q["text"] = await get_fresh_question(
                            current_q["day"], 
                            session["candidate"],
                            session["round_number"]
                        )
                    
                    # Evaluate answer
                    evaluation = await evaluate_answer(current_q["text"], user_msg)
                    score = evaluation.get('score', 0)
                    session["scores"].append(score)
                    current_q["score"] = score
                    
                    logger.info(f"📊 Score for this answer: {score}/10")
                    
                    if score >= 6:
                        # Good answer - move to next
                        current_q["answered"] = True
                        current_q["asked"] = True
                        session["answered_count"] += 1
                        
                        if session["answered_count"] >= 8:
                            logger.info(f"🏁 Round {session['round_number']} complete!")
                            result = calculate_final_score(session["scores"])
                            
                            session["answered_count"] = 0
                            session["current_index"] = 0
                            session["scores"] = []
                            session["round_number"] += 1
                            
                            new_days = get_next_days(session["used_days"])
                            session["used_days"].extend(new_days)
                            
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
                                reply=f"🎉 Round {session['round_number'] - 1} complete!\n\n📊 Score: {result['score_percentage']}%\n\n{result['summary']}\n\n💪 Strengths: {', '.join(result['strengths'])}\n🔍 Gaps: {', '.join(result['gaps'])}\n📌 Next: {', '.join(result['next'])}\n\n---\n\n🚀 Starting Round {session['round_number']} with NEW questions!",
                                done=False,
                                feedback=result
                            )
                        
                        session["current_index"] += 1
                    else:
                        # Poor answer - ask follow-up
                        followup = evaluation.get('followup', "Can you provide more technical depth?")
                        session["waiting_for_followup"] = True
                        session["history"].append({"role": "assistant", "content": followup})
                        return InterviewResponse(reply=followup, done=False, feedback=None)
        
        # --- Ask next question ---
        current_idx = session["current_index"]
        
        # Find next unanswered question
        while current_idx < len(session["questions"]) and (session["questions"][current_idx]["asked"] or session["questions"][current_idx]["answered"]):
            current_idx += 1
        
        session["current_index"] = current_idx
        
        # Add more questions if needed
        if current_idx >= len(session["questions"]):
            next_day = get_next_days(session["used_days"])[0]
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
            q["text"] = await get_fresh_question(
                q["day"], 
                session["candidate"],
                session["round_number"]
            )
        
        q["asked"] = True
        session["history"].append({"role": "assistant", "content": q["text"]})
        logger.info(f"❓ Asking: '{q['text'][:100]}...'")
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