from langchain_groq import ChatGroq
from dotenv import load_dotenv
import json
import time
load_dotenv()


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3,        # more focused, less random
    max_tokens=1500         # longer, deeper responses
)



def planner_agent(topic: str) -> dict:
    prompt = f"""
    You are a research planner agent. Your job is to break down a research topic into specific sub-questions.
    
    Research Topic: {topic}
    
    Return a JSON object with this exact structure:
    {{
        "topic": "the main research topic",
        "sub_questions": [
            {{
                "id": 1,
                "question": "specific sub-question",
                "agent_type": "search",
                "priority": "high"
            }},
            {{
                "id": 2,
                "question": "specific sub-question",
                "agent_type": "search",
                "priority": "medium"
            }}
        ],
        "total_questions": 5
    }}
    
    Generate exactly 5 sub-questions that cover the topic comprehensively.
    Return ONLY the JSON object, no extra text.
    """
    
    response = llm.invoke(prompt)
    time.sleep(5)
    
    # Clean response and parse JSON
    raw = response.content.strip()
    
    # Remove markdown code blocks if present
    if "```json" in raw:
        raw = raw.split("```json")[1].split("```")[0].strip()
    elif "```" in raw:
        raw = raw.split("```")[1].split("```")[0].strip()
    
    plan = json.loads(raw)
    return plan


# Test it
if __name__ == "__main__":
    topic = "What is the impact of Artificial Intelligence on jobs?"
    
    print(f"Planning research for: {topic}")
    print("-" * 50)
    
    plan = planner_agent(topic)
    
    print(f"Topic: {plan['topic']}")
    print(f"Total Questions: {plan['total_questions']}")
    print("\nSub-questions:")
    for q in plan['sub_questions']:
        print(f"  {q['id']}. [{q['priority'].upper()}] {q['question']}")