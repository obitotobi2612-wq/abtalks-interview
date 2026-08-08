import os
import json
import logging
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

# ---------- Pre-written Questions ----------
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

# ---------- Core Functions ----------
def get_question_for_day(day: int) -> str:
    """Get a question for a specific day."""
    if day in FALLBACK_QUESTIONS:
        return FALLBACK_QUESTIONS[day]
    
    day_data = DAYS_LOOKUP.get(day)
    if day_data:
        return f"Can you explain the key concepts from Day {day}: {day_data.get('title', '')}?"
    
    return f"Can you describe what you learned on Day {day}?"

async def evaluate_answer_with_llm(question: str, answer: str) -> Dict[str, Any]:
    """Evaluate answer using LLM for quality and correctness."""
    prompt = f"""
You are an expert technical interviewer. Evaluate the following answer for quality and correctness.

Question: {question}

Candidate's Answer: {answer}

Please evaluate based on:
1. Technical accuracy (Is the information correct?)
2. Completeness (Does it cover the key points?)
3. Clarity (Is it well explained?)
4. Depth (Does it go beyond surface level?)

Return your evaluation in this EXACT JSON format:
{{
    "score": 0-10,
    "status": "excellent" or "good" or "average" or "poor",
    "feedback": "Brief feedback on the answer",
    "followup": "Follow-up question if needed, or 'none' if the answer is sufficient"
}}

If the answer is excellent (score 8-10), set status to "excellent" and followup to "none".
If the answer is good (score 6-7), set status to "good" and followup to "none".
If the answer is average (score 4-5), set status to "average" and provide a follow-up.
If the answer is poor (score 0-3), set status to "poor" and provide a follow-up.

Return ONLY the JSON, nothing else.
"""
    
    try:
        response = await call_llm([{"role": "user", "content": prompt}], temperature=0.3)
        if response:
            # Try to parse JSON
            result = json.loads(response)
            return result
    except Exception as e:
        logger.error(f"LLM evaluation error: {e}")
    
    # Fallback to word count evaluation
    word_count = len(answer.split())
    if word_count >= 30:
        return {"score": 8, "status": "good", "feedback": "Good answer.", "followup": "none"}
    elif word_count >= 15:
        return {"score": 5, "status": "average", "feedback": "Could use more detail.", "followup": "Can you provide more technical details?"}
    else:
        return {"score": 2, "status": "poor", "feedback": "Answer is too brief.", "followup": "Could you elaborate more on this topic?"}

def generate_feedback(history: List[Dict[str, str]], round_number: int) -> Dict[str, Any]:
    """Generate structured feedback for a round."""
    user_messages = [msg for msg in history if msg["role"] == "user"]
    total_answers = len(user_messages)
    
    if total_answers == 0:
        return {
            "summary": "No answers provided in this round.",
            "strengths": [],
            "gaps": ["No interview data available"],
            "next": ["Please complete the interview"]
        }
    
    # Score each answer based on content
    scores = []
    for msg in user_messages:
        word_count = len(msg["content"].split())
        if word_count >= 30:
            scores.append(3)
        elif word_count >= 15:
            scores.append(2)
        else:
            scores.append(1)
    
    avg_score = sum(scores) / len(scores) if scores else 0
    
    if avg_score >= 2.5:
        return {
            "summary": f"🎉 Round {round_number} - Outstanding performance! You demonstrated strong technical knowledge and clear communication skills.",
            "strengths": [
                "Provided detailed technical explanations",
                "Showed deep understanding of core concepts",
                "Communicated ideas clearly and confidently",
                "Demonstrated practical knowledge of AI tools"
            ],
            "gaps": [
                "Could provide more real-world examples",
                "Some answers could be more concise"
            ],
            "next": [
                "Review advanced topics like multi-agent systems",
                "Practice system design interviews",
                "Build a portfolio project"
            ]
        }
    elif avg_score >= 1.8:
        return {
            "summary": f"📊 Round {round_number} - Solid performance! You have a good foundation in AI concepts.",
            "strengths": [
                "Good understanding of basic concepts",
                "Clear communication style",
                "Willingness to learn"
            ],
            "gaps": [
                "Need more depth in technical explanations",
                "Some answers were too brief",
                "Could use more specific examples"
            ],
            "next": [
                "Review the curriculum topics you struggled with",
                "Practice explaining concepts out loud",
                "Build hands-on projects"
            ]
        }
    else:
        return {
            "summary": f"📚 Round {round_number} - The interview revealed areas for improvement in technical understanding.",
            "strengths": [
                "Showed willingness to engage with the material",
                "Honest about knowledge gaps"
            ],
            "gaps": [
                "Limited technical depth in most answers",
                "Uncertainty in many responses",
                "Need more practical experience"
            ],
            "next": [
                "Revisit the core modules of the AI Cohort",
                "Build more hands-on projects",
                "Practice with mock interviews",
                "Join study groups for peer learning"
            ]
        }

# ---------- Get Next Question Day ----------
def get_next_question_day(used_days: List[int]) -> int:
    """Get the next available day for a question."""
    all_days = list(range(1, 32))
    available_days = [d for d in all_days if d not in used_days]
    
    if available_days:
        return available_days[0]
    else:
        return 7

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
                raise HTTPException(status_code=400, detail="candidate required for new session")
            
            candidate = Candidate(**request["candidate"])
            logger.info(f"🆕 New session started for: {candidate.member.name}")
            
            initial_days = [7, 8, 10, 12, 16, 22, 23, 28]
            questions = []
            for day in initial_days:
                questions.append({
                    "day": day,
                    "text": get_question_for_day(day),
                    "asked": False,
                    "answered": False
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
                "round_complete": False
            }
            
            logger.info(f"📋 Created Round 1 with {len(questions)} questions")
        
        session = sessions[session_id]
        
        # --- Continuation (candidate replied) ---
        if "message" in request:
            user_msg = request["message"]
            session["history"].append({"role": "user", "content": user_msg})
            logger.info(f"💬 Received answer: '{user_msg[:50]}...'")
            
            # If we were waiting for follow-up
            if session.get("waiting_for_followup"):
                session["waiting_for_followup"] = False
                session["followup_question"] = None
                current_idx = session["current_index"] - 1
                if current_idx < len(session["questions"]):
                    session["questions"][current_idx]["answered"] = True
                    session["questions"][current_idx]["asked"] = True
                session["answered_count"] += 1
                session["total_answered"] += 1
                logger.info(f"✅ Follow-up answered. {session['answered_count']}/8 in this round")
                
                # Check if round is complete (8 questions answered)
                if session["answered_count"] >= 8:
                    session["round_complete"] = True
                    feedback = generate_feedback(session["history"], session["round_number"])
                    logger.info(f"🏁 Round {session['round_number']} complete!")
                    
                    session["answered_count"] = 0
                    session["current_index"] = 0
                    session["round_number"] += 1
                    
                    new_days = []
                    for _ in range(8):
                        next_day = get_next_question_day(session["used_days"])
                        new_days.append(next_day)
                        session["used_days"].append(next_day)
                    
                    new_questions = []
                    for day in new_days:
                        new_questions.append({
                            "day": day,
                            "text": get_question_for_day(day),
                            "asked": False,
                            "answered": False
                        })
                    
                    session["questions"] = new_questions
                    session["round_complete"] = False
                    
                    return InterviewResponse(
                        reply=f"🎉 Round {session['round_number'] - 1} complete! Here's your feedback for this round.\n\n{feedback['summary']}\n\n💪 Strengths: {', '.join(feedback['strengths'])}\n🔍 Gaps: {', '.join(feedback['gaps'])}\n📌 Next Steps: {', '.join(feedback['next'])}\n\n---\n\n🚀 Starting Round {session['round_number']} with new questions!",
                        done=False,
                        feedback=feedback
                    )
                
                session["current_index"] += 1
            
            # If not waiting for follow-up - evaluate answer
            else:
                current_idx = session["current_index"]
                if current_idx < len(session["questions"]):
                    current_q = session["questions"][current_idx]
                    
                    # Use LLM to evaluate the answer
                    evaluation = await evaluate_answer_with_llm(current_q["text"], user_msg)
                    logger.info(f"📊 Evaluation: {evaluation.get('status', 'unknown')} (score: {evaluation.get('score', 0)})")
                    
                    # Check if answer is good enough (score >= 6)
                    if evaluation.get('score', 0) >= 6:
                        # Answer is sufficient
                        current_q["answered"] = True
                        current_q["asked"] = True
                        session["answered_count"] += 1
                        session["total_answered"] += 1
                        logger.info(f"✅ Answer accepted. {session['answered_count']}/8 in this round")
                        
                        if session["answered_count"] >= 8:
                            session["round_complete"] = True
                            feedback = generate_feedback(session["history"], session["round_number"])
                            logger.info(f"🏁 Round {session['round_number']} complete!")
                            
                            session["answered_count"] = 0
                            session["current_index"] = 0
                            session["round_number"] += 1
                            
                            new_days = []
                            for _ in range(8):
                                next_day = get_next_question_day(session["used_days"])
                                new_days.append(next_day)
                                session["used_days"].append(next_day)
                            
                            new_questions = []
                            for day in new_days:
                                new_questions.append({
                                    "day": day,
                                    "text": get_question_for_day(day),
                                    "asked": False,
                                    "answered": False
                                })
                            
                            session["questions"] = new_questions
                            session["round_complete"] = False
                            
                            return InterviewResponse(
                                reply=f"🎉 Round {session['round_number'] - 1} complete! Here's your feedback for this round.\n\n{feedback['summary']}\n\n💪 Strengths: {', '.join(feedback['strengths'])}\n🔍 Gaps: {', '.join(feedback['gaps'])}\n📌 Next Steps: {', '.join(feedback['next'])}\n\n---\n\n🚀 Starting Round {session['round_number']} with new questions!",
                                done=False,
                                feedback=feedback
                            )
                        
                        session["current_index"] += 1
                    else:
                        # Answer needs improvement - ask follow-up
                        followup_msg = evaluation.get('followup', "Can you provide more technical depth in your answer?")
                        session["waiting_for_followup"] = True
                        session["followup_question"] = followup_msg
                        session["history"].append({"role": "assistant", "content": followup_msg})
                        return InterviewResponse(reply=followup_msg, done=False, feedback=None)
                else:
                    session["current_index"] = 0
        
        # --- Ask the next question ---
        current_idx = session["current_index"]
        
        while current_idx < len(session["questions"]) and (session["questions"][current_idx]["asked"] or session["questions"][current_idx]["answered"]):
            current_idx += 1
        
        session["current_index"] = current_idx
        
        if current_idx >= len(session["questions"]):
            next_day = get_next_question_day(session["used_days"])
            session["used_days"].append(next_day)
            session["questions"].append({
                "day": next_day,
                "text": get_question_for_day(next_day),
                "asked": False,
                "answered": False
            })
        
        q = session["questions"][current_idx]
        q["asked"] = True
        
        session["history"].append({"role": "assistant", "content": q["text"]})
        logger.info(f"❓ Asking question: '{q['text'][:50]}...' (Day {q['day']}, Round {session['round_number']})")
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