# AI Usage Log - Interview Agent

This document logs all prompts used to build the AI Interview Agent for the ABTalks Hackathon.

---

## Prompt 1: Generate MCQ Question

**Purpose:** Generate a multiple-choice question with 4 options for the interview.

**Prompt Template:**
Create a MULTIPLE CHOICE question for a technical interview.

Topic: {title}
Concepts: {objectives}
Tools: {tools}

Candidate: {jobRole} with {yearsExperience} years experience

Return ONLY JSON:
{
    "question": "question text",
    "options": ["A) Option 1", "B) Option 2", "C) Option 3", "D) Option 4"],
    "correct": "A",
    "explanation": "brief explanation"
}

**Example Output:**
{
    "question": "What is the role of embeddings in natural language processing?",
    "options": [
        "A) To convert text into dense vectors",
        "B) To compress images",
        "C) To tokenize text",
        "D) To train models"
    ],
    "correct": "A",
    "explanation": "Embeddings are numerical representations of text that capture semantic meaning."
}

---

## Prompt 2: MCQ Evaluation

**Purpose:** Evaluate the candidate's selected answer against the correct answer.

**Method:** Deterministic comparison (exact match)
- User types `A`, `B`, `C`, or `D`
- Compares against the `correct` field from the MCQ data
- Score: 10 points for correct, 0 for incorrect

**Example Evaluation:**
Question: What is the role of embeddings?
Correct Answer: A
User Answer: A
Result: ✅ Correct (10/10)

---

## Prompt 3: Generate Feedback

**Purpose:** Generate structured feedback after the interview is complete.

**Prompt Template:**
Based on the following interview transcript, provide structured feedback in JSON format.

Transcript:
{transcript}

Return ONLY JSON with this exact structure:
{
    "summary": "Overall summary of the candidate's performance",
    "strengths": ["Strength 1", "Strength 2", "Strength 3"],
    "gaps": ["Gap 1", "Gap 2", "Gap 3"],
    "next": ["Recommendation 1", "Recommendation 2", "Recommendation 3"]
}

**Example Output:**
{
    "summary": "🎉 Outstanding performance!",
    "strengths": ["Deep understanding", "Clear explanations"],
    "gaps": ["Explore advanced topics"],
    "next": ["Try system design", "Build projects"]
}

---

## Fallback Questions (No API)

When the Groq API is unavailable, the system uses pre-written MCQs for all 31 curriculum days. Here's an example:

{
    "question": "What is the role of embeddings in natural language processing?",
    "options": [
        "A) To convert text into dense vectors",
        "B) To compress images",
        "C) To tokenize text",
        "D) To train models"
    ],
    "correct": "A",
    "explanation": "Embeddings are numerical representations of text that capture semantic meaning."
}

---

## AI Model Information

- **Model:** Llama 3 70B
- **Provider:** Groq Cloud
- **API Type:** OpenAI-compatible
- **Temperature Settings:**
  - Question Generation: 0.8
  - Feedback Generation: 0.3

---

## How Prompts Were Used in the Project

| Prompt | Location in Code | Purpose |
|--------|------------------|---------|
| Generate MCQ | `generate_mcq()` function | Creates MCQ with 4 options |
| MCQ Evaluation | `interview()` function | Compares user answer to correct answer |
| Generate Feedback | `calc_score()` function | Creates final report based on score |