from langchain_groq import ChatGroq
from ddgs import DDGS
import wikipedia
from dotenv import load_dotenv
import time

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3,        # more focused, less random
    max_tokens=1500         # longer, deeper responses
)



def search_web(query: str, max_results: int = 5) -> list:
    """Search real web using DuckDuckGo"""
    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r["title"],
                    "snippet": r["body"],
                    "url": r["href"]
                })
    except Exception as e:
        print(f"⚠️ Web search error: {e}")
    return results


def search_wikipedia(query: str) -> str:
    """Get deep info from Wikipedia"""
    try:
        page = wikipedia.summary(query, sentences=10)
        return page
    except:
        return ""


def search_agent(question: str) -> dict:
    """
    For each sub-question:
    1. Search web (DuckDuckGo)
    2. Search Wikipedia
    3. Use LLM to synthesize findings deeply
    """
    print(f"\n🔍 Searching: {question}")

    # Step 1: Web search
    web_results = search_web(question, max_results=5)

    # Step 2: Wikipedia search
    wiki_result = search_wikipedia(question)

    # Step 3: Build context from all sources
    context = ""

    context += "=== WEB SEARCH RESULTS ===\n"
    for i, r in enumerate(web_results):
        context += f"\nSource {i+1}: {r['title']}\n"
        context += f"URL: {r['url']}\n"
        context += f"Content: {r['snippet']}\n"

    if wiki_result:
        context += "\n=== WIKIPEDIA ===\n"
        context += wiki_result

    # Step 4: LLM does deep analysis on real search results
    prompt = f"""
    You are a deep research analyst. Based on the following real search results, 
    provide a comprehensive and detailed answer to this question.
    
    Question: {question}
    
    Search Results:
    {context}
    
    Instructions:
    - Analyze ALL the sources provided
    - Give a detailed, in-depth answer (at least 300 words)
    - Mention specific facts, statistics, and examples from the sources
    - Identify key themes and patterns
    - Note any contradictions between sources
    - Rate your confidence in this answer (0-1)
    - Always extract specific numbers, statistics, and percentages
    - Always extract real company names and case studies
    - Never use vague statements
    
    Format your response as:
    ANSWER: [detailed answer here]
    KEY_FACTS: [bullet points of key facts]
    SOURCES_USED: [number of sources analyzed]
    CONFIDENCE: [0.0 to 1.0]
    """

    response = llm.invoke(prompt)
    time.sleep(5)
    raw = response.content.strip()

    # Parse response
    result = {
        "question": question,
        "raw_answer": raw,
        "web_sources": web_results,
        "wiki_used": bool(wiki_result),
        "total_sources": len(web_results) + (1 if wiki_result else 0)
    }

    return result


# Test it
if __name__ == "__main__":
    # Install wikipedia if not installed
    try:
        import wikipedia
    except:
        import subprocess
        subprocess.run(["pip", "install", "wikipedia"])
        import wikipedia

    question = "Which industries are most likely to be automated by Artificial Intelligence?"

    print("=" * 60)
    print("SEARCH AGENT TEST")
    print("=" * 60)

    result = search_agent(question)

    print(f"\n📋 Question: {result['question']}")
    print(f"📊 Total Sources Used: {result['total_sources']}")
    print(f"🌐 Web Sources: {len(result['web_sources'])}")
    print(f"📖 Wikipedia Used: {result['wiki_used']}")
    print(f"\n📝 Answer:\n{result['raw_answer']}")