from langchain_groq import ChatGroq
from dotenv import load_dotenv
import time
load_dotenv()


llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,        # more focused, less random
    max_tokens=1500         # longer, deeper responses
)



def analyst_agent(research_plan: dict, search_results: list) -> dict:
    """
    Analyst Agent:
    1. Takes all search results
    2. Synthesizes findings across all sub-questions
    3. Finds patterns and connections
    4. Flags contradictions
    5. Scores reliability
    """
    print("\n🧠 Analyst Agent starting deep analysis...")

    # Build full context from all search results
    full_context = ""
    for i, result in enumerate(search_results):
        full_context += f"\n{'='*50}\n"
        full_context += f"SUB-QUESTION {i+1}: {result['question']}\n"
        full_context += f"Sources Used: {result['total_sources']}\n"
        full_context += f"Findings:\n{result['raw_answer']}\n"

    prompt = f"""
    You are a senior research analyst. You have been given research findings 
    from multiple sub-questions about a topic. Your job is to deeply analyze 
    and synthesize all findings into a comprehensive analysis.
    
    MAIN TOPIC: {research_plan['topic']}
    
    ALL RESEARCH FINDINGS:
    {full_context}
    
    Your task:
    1. SYNTHESIZE all findings into a coherent analysis
    2. IDENTIFY the top 5 key themes across all findings
    3. FIND connections and patterns between different sub-questions
    4. FLAG any contradictions or conflicting information
    5. ASSESS overall reliability of the research (0-1)
    6. PROVIDE actionable insights based on findings

     Instructions:
    - Analyze ALL the sources provided
    - Give a detailed, in-depth answer (at least 400 words in SYNTHESIS)
    - Mention specific facts, statistics, and examples from the sources
    - Identify key themes and patterns
    - Note any contradictions between sources
    - Rate your confidence in this answer (0-1)
    - Always extract specific numbers, statistics, and percentages
    - Always extract real company names and case studies
    - Never use vague statements
    
    Format your response EXACTLY like this:
    
    SYNTHESIS:
    [Write a comprehensive 400+ word synthesis of all findings]
    
    KEY_THEMES:
    1. [Theme 1 with explanation]
    2. [Theme 2 with explanation]
    3. [Theme 3 with explanation]
    4. [Theme 4 with explanation]
    5. [Theme 5 with explanation]
    
    CONNECTIONS:
    [Explain how different sub-questions relate to each other]
    
    CONTRADICTIONS:
    [List any conflicting information found across sources]
    
    ACTIONABLE_INSIGHTS:
    1. [Insight 1]
    2. [Insight 2]
    3. [Insight 3]
    
    RELIABILITY_SCORE: [0.0 to 1.0]
    OVERALL_CONFIDENCE: [0.0 to 1.0]
    """

    response = llm.invoke(prompt)
    time.sleep(5)
    raw = response.content.strip()

    # Parse sections
    def extract_section(text, section_name):
        try:
            start = text.find(f"{section_name}:")
            if start == -1:
                return ""
            start += len(f"{section_name}:")
            # Find next section
            next_sections = [
                "KEY_THEMES:", "CONNECTIONS:", "CONTRADICTIONS:",
                "ACTIONABLE_INSIGHTS:", "RELIABILITY_SCORE:", 
                "OVERALL_CONFIDENCE:", "SYNTHESIS:"
            ]
            end = len(text)
            for ns in next_sections:
                pos = text.find(ns, start)
                if pos != -1 and pos < end:
                    end = pos
            return text[start:end].strip()
        except:
            return ""

    analysis = {
        "topic": research_plan['topic'],
        "synthesis": extract_section(raw, "SYNTHESIS"),
        "key_themes": extract_section(raw, "KEY_THEMES"),
        "connections": extract_section(raw, "CONNECTIONS"),
        "contradictions": extract_section(raw, "CONTRADICTIONS"),
        "actionable_insights": extract_section(raw, "ACTIONABLE_INSIGHTS"),
        "reliability_score": extract_section(raw, "RELIABILITY_SCORE"),
        "overall_confidence": extract_section(raw, "OVERALL_CONFIDENCE"),
        "raw_analysis": raw,
        "total_sub_questions": len(search_results)
    }

    return analysis


# Test it
if __name__ == "__main__":
    # Import other agents
    from planner_agent import planner_agent
    from search_agent import search_agent

    topic = "What is the impact of Artificial Intelligence on jobs?"

    print("=" * 60)
    print("FULL PIPELINE TEST: Planner → Search → Analyst")
    print("=" * 60)

    # Step 1: Plan
    print("\n📋 Step 1: Planning...")
    plan = planner_agent(topic)
    print(f"✅ Generated {plan['total_questions']} sub-questions")

    # Step 2: Search all sub-questions
    print("\n🔍 Step 2: Searching all sub-questions...")
    search_results = []
    for q in plan['sub_questions']:
        result = search_agent(q['question'])
        search_results.append(result)
        print(f"✅ Q{q['id']}: Found {result['total_sources']} sources")

    # Step 3: Analyze
    print("\n🧠 Step 3: Analyzing all findings...")
    analysis = analyst_agent(plan, search_results)

    print("\n" + "=" * 60)
    print("ANALYST REPORT")
    print("=" * 60)
    print(f"\n📌 Topic: {analysis['topic']}")
    print(f"📊 Reliability Score: {analysis['reliability_score']}")
    print(f"🎯 Overall Confidence: {analysis['overall_confidence']}")
    print(f"\n📝 SYNTHESIS:\n{analysis['synthesis']}")
    print(f"\n🔑 KEY THEMES:\n{analysis['key_themes']}")
    print(f"\n🔗 CONNECTIONS:\n{analysis['connections']}")
    print(f"\n⚠️ CONTRADICTIONS:\n{analysis['contradictions']}")
    print(f"\n💡 ACTIONABLE INSIGHTS:\n{analysis['actionable_insights']}")