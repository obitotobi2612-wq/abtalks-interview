# AI Usage Log - Interview Agent

This document logs all prompts used to build the AI Interview Agent for the ABTalks Hackathon.

---

## Prompt 1: Generate Interview Question

**Purpose:** Generate a technical interview question based on the curriculum day and candidate profile.

**Prompt Template:**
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

**Example Input:**
- Day: 7
- Title: "Embeddings Explained"
- Candidate: Software Engineer with 5 years experience

**Example Output:**
Can you explain what embeddings are and why they are important in AI applications?

---

## Prompt 2: Evaluate Answer & Generate Follow-up

**Purpose:** Evaluate if the candidate's answer is sufficient or needs a follow-up question.

**Prompt Template:**
You are evaluating a candidate's answer in a technical interview.

Question: {question}
Candidate's Answer: {answer}

Evaluate the answer quality. If the answer is sufficient (shows good understanding), reply with exactly "SUFFICIENT".
If the answer needs more depth, generate a specific follow-up question to probe deeper.
The follow-up should be a natural continuation of the conversation.

Return ONLY "SUFFICIENT" OR a single follow-up question text.

**Example Input:**
- Question: "What are embeddings?"
- Answer: "They are vector representations of text."

**Example Output:**
Can you elaborate on how embeddings capture semantic meaning and how they are generated?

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
    "summary": "Strong performance! The candidate demonstrated good understanding of core concepts.",
    "strengths": ["Clear explanations", "Good technical knowledge", "Confident responses"],
    "gaps": ["Could provide more specific examples"],
    "next": ["Continue with advanced topics", "Practice system design"]
}

---

## AI Model Information

- **Model:** Llama 3 70B
- **Provider:** Groq Cloud
- **API Type:** OpenAI-compatible
- **Temperature Settings:**
  - Question Generation: 0.8
  - Answer Evaluation: 0.5
  - Feedback Generation: 0.3

## Prompt Iteration Process

1. Initial prompts were tested with sample candidates.
2. Refined questions to be more specific and technical.
3. Adjusted evaluation to identify weak answers.
4. Structured feedback for JSON output.

## How Prompts Were Used in the Project

| Prompt | Location in Code | Purpose |
|--------|------------------|---------|
| Generate Question | generate_question() function | Creates interview questions |
| Evaluate Answer | evaluate_answer() function | Checks answer quality |
| Generate Feedback | generate_feedback() function | Creates final report |