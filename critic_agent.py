from langchain_groq import ChatGroq
from dotenv import load_dotenv
import time
load_dotenv()


llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.1,  # very low temperature for strict evaluation
    max_tokens=1500
)



def is_pass(critique):
    """
    Custom pass logic to avoid overly strict failures
    """
    try:
        score = float(critique["final_quality_score"] or 0)
        factual = float(critique["factual_accuracy_score"] or 0)
        logical = float(critique["logical_consistency_score"] or 0)

        if score >= 0.75:
            return True
        return False
    except:
        return False


def critic_agent(analysis: dict) -> dict:
    """
    Critic Agent:
    1. Reviews analyst output strictly
    2. Checks for logical gaps
    3. Detects potential hallucinations
    4. Gives pass/fail verdict
    5. Provides specific revision requests if failed
    """
    print("\n🔍 Critic Agent reviewing analysis...")

    prompt = f"""
    You are an extremely strict research critic and fact-checker. 
    Your job is to critically evaluate a research analysis and identify 
    any weaknesses, gaps, or potential issues.

     IMPORTANT RULES:
    - Be very critical of logic and reasoning.
    - Do NOT automatically FAIL due to missing citations.
    - If citations are missing:
        → Lower factual accuracy score
        → Increase hallucination risk
        → BUT only FAIL if claims seem fabricated or misleading
    - Missing citations alone ≠ FAIL
    - Logical gaps or contradictions = FAIL
    - FAIL if analysis has no specific numbers, statistics, or percentages
    - FAIL if analysis uses vague statements instead of real company examples
    - FAIL if recommendations are generic and not actionable
    - FAIL if price table has identical percentage increases across all items
    - FAIL if company names like Samsung, Micron, SK Hynix are not mentioned
    - FAIL if recommendations don't relate directly to the topic
    
    TOPIC: {analysis['topic']}
    
    SYNTHESIS TO REVIEW:
    {analysis['synthesis']}
    
    KEY THEMES TO REVIEW:
    {analysis['key_themes']}
    
    CONNECTIONS TO REVIEW:
    {analysis['connections']}
    
    CONTRADICTIONS FOUND:
    {analysis['contradictions']}
    
    ACTIONABLE INSIGHTS TO REVIEW:
    {analysis['actionable_insights']}
    
    RELIABILITY SCORE CLAIMED: {analysis['reliability_score']}
    
    Evaluate the analysis on these criteria:
    
    1. FACTUAL_ACCURACY: Are claims reasonable even if not cited?
    2. LOGICAL_CONSISTENCY: Does the reasoning make sense?
    3. COMPLETENESS: Are all important aspects covered?
    4. HALLUCINATION_CHECK: Any fabricated or exaggerated claims?
    5. BIAS_CHECK: Is the analysis balanced?
    6. CITATION_QUALITY: Are sources referenced (if present)?
    7. DEPTH_CHECK: Is the analysis deep enough?
    
    Format your response EXACTLY like this:
    
    VERDICT: [PASS or FAIL]
    
    FACTUAL_ACCURACY_SCORE: [0.0 to 1.0]
    LOGICAL_CONSISTENCY_SCORE: [0.0 to 1.0]
    COMPLETENESS_SCORE: [0.0 to 1.0]
    HALLUCINATION_RISK: [LOW, MEDIUM, or HIGH]
    BIAS_LEVEL: [LOW, MEDIUM, or HIGH]
    DEPTH_SCORE: [0.0 to 1.0]
    
    STRENGTHS:
    1. [Strength 1]
    2. [Strength 2]
    3. [Strength 3]
    
    WEAKNESSES:
    1. [Weakness 1]
    2. [Weakness 2]
    3. [Weakness 3]
    
    MISSING_INFORMATION:
    [What important information is missing from the analysis]
    
    REVISION_REQUESTS:
    [If FAIL: specific instructions for what needs to be fixed]
    [If PASS: write "No revisions needed"]
    
    FINAL_QUALITY_SCORE: [0.0 to 1.0]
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
            next_sections = [
                "VERDICT:", "FACTUAL_ACCURACY_SCORE:", "LOGICAL_CONSISTENCY_SCORE:",
                "COMPLETENESS_SCORE:", "HALLUCINATION_RISK:", "BIAS_LEVEL:",
                "DEPTH_SCORE:", "STRENGTHS:", "WEAKNESSES:", "MISSING_INFORMATION:",
                "REVISION_REQUESTS:", "FINAL_QUALITY_SCORE:"
            ]
            end = len(text)
            for ns in next_sections:
                pos = text.find(ns, start)
                if pos != -1 and pos < end:
                    end = pos
            return text[start:end].strip()
        except:
            return ""

    verdict = extract_section(raw, "VERDICT")
    final_score = extract_section(raw, "FINAL_QUALITY_SCORE")

    critique = {
        "verdict": verdict,
        "factual_accuracy_score": extract_section(raw, "FACTUAL_ACCURACY_SCORE"),
        "logical_consistency_score": extract_section(raw, "LOGICAL_CONSISTENCY_SCORE"),
        "completeness_score": extract_section(raw, "COMPLETENESS_SCORE"),
        "hallucination_risk": extract_section(raw, "HALLUCINATION_RISK"),
        "bias_level": extract_section(raw, "BIAS_LEVEL"),
        "depth_score": extract_section(raw, "DEPTH_SCORE"),
        "strengths": extract_section(raw, "STRENGTHS"),
        "weaknesses": extract_section(raw, "WEAKNESSES"),
        "missing_information": extract_section(raw, "MISSING_INFORMATION"),
        "revision_requests": extract_section(raw, "REVISION_REQUESTS"),
        "final_quality_score": final_score,
        "passed": is_pass({
            "final_quality_score": final_score,
            "factual_accuracy_score": extract_section(raw, "FACTUAL_ACCURACY_SCORE"),
            "logical_consistency_score": extract_section(raw, "LOGICAL_CONSISTENCY_SCORE")
        }),
        "raw_critique": raw
    }

    return critique


def run_with_retry(plan, search_results, analyst_fn, max_retries=3):
    """
    Retry loop:
    - Run analyst
    - Run critic
    - If fail → retry analyst with critique guidance
    - Max 3 retries
    """
    from analyst_agent import analyst_agent

    retries = 0
    critique = None

    while retries < max_retries:
        print(f"\n🔄 Attempt {retries + 1} of {max_retries}")

        # Run analyst
        analysis = analyst_fn(plan, search_results)

        # Run critic
        critique = critic_agent(analysis)

        print(f"⚖️  Verdict: {critique['verdict']}")
        print(f"📊 Quality Score: {critique['final_quality_score']}")

        if critique['passed']:
            print("✅ Analysis PASSED critic review!")
            return analysis, critique

        print(f"❌ Analysis FAILED. Retrying with feedback...")
        print(f"📝 Revision needed: {critique['revision_requests'][:200]}...")

        # Improved feedback for better retries
        feedback = {
            "question": "CRITIC REVISION INSTRUCTIONS",
            "raw_answer": f"""
REVISION REQUESTS:
{critique['revision_requests']}

MISSING INFO:
{critique['missing_information']}

INSTRUCTIONS:
- Fix logical gaps
- Improve reasoning
- Strengthen claims even without citations
- Add missing important aspects
""",
            "web_sources": [],
            "wiki_used": False,
            "total_sources": 0
        }

        search_results_with_feedback = search_results + [feedback]
        search_results = search_results_with_feedback

        retries += 1

    print(f"⚠️  Max retries reached. Using best available analysis.")
    return analysis, critique