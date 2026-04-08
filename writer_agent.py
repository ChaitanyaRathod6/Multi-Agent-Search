from langchain_groq import ChatGroq
from dotenv import load_dotenv
from datetime import datetime
import time

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.1,
    max_tokens=2500
)


def writer_agent(analysis: dict, critique: dict, search_results: list) -> dict:
    """
    Writer Agent:
    1. Takes final analysis + critic feedback + raw search results
    2. Writes a full professional research report in Markdown
    3. Addresses weaknesses flagged by the Critic
    4. Adds proper citations, executive summary, and confidence scores
    5. Saves as .md and .pdf (via fpdf2 — pure Python, no system libs needed)
    """
    print("\n✍️  Writer Agent generating final report...")

    # Build citations list from web sources
    all_sources = []
    source_index = 1
    for result in search_results:
        for src in result.get("web_sources", []):
            all_sources.append({
                "index": source_index,
                "title": src.get("title", "Unknown Source"),
                "url":   src.get("url", "")
            })
            source_index += 1

    citations_text = "\n".join(
        [f"[{s['index']}] {s['title']} — {s['url']}" for s in all_sources]
    )

    weaknesses    = critique.get("weaknesses", "None identified")
    missing_info  = critique.get("missing_information", "None")
    quality_score = critique.get("final_quality_score", "N/A")
    hallucination = critique.get("hallucination_risk", "N/A")
    bias_level    = critique.get("bias_level", "N/A")
    strengths     = critique.get("strengths", "N/A")

    # Get today's date
    today = datetime.now().strftime("%B %d, %Y")

    prompt = f"""
You are a world-class research report writer. Write a comprehensive, professional 
research report based on the findings below.

IMPORTANT METADATA RULES:
- Today's date is {today} — use this EXACT date in the report
- Hallucination Risk must be EXACTLY: {hallucination}
- Bias Level must be EXACTLY: {bias_level}
- Never change or override these values in the metadata

TOPIC: {analysis['topic']}

SYNTHESIS FROM ANALYST:
{analysis['synthesis']}

KEY THEMES:
{analysis['key_themes']}

CONNECTIONS BETWEEN FINDINGS:
{analysis['connections']}

CONTRADICTIONS FOUND:
{analysis['contradictions']}

ACTIONABLE INSIGHTS:
{analysis['actionable_insights']}

RELIABILITY SCORE: {analysis['reliability_score']}

CRITIC STRENGTHS (highlight these):
{strengths}

CRITIC WEAKNESSES TO ADDRESS:
{weaknesses}

MISSING INFORMATION TO INCLUDE:
{missing_info}

AVAILABLE CITATIONS (use [N] inline):
{citations_text}

Write a full professional research report in Markdown. Include ALL of these sections:

1. Title (compelling, descriptive)
2. Metadata block — Date: {today}, Topic, Confidence Score, Hallucination Risk: {hallucination}, Bias Level: {bias_level}
3. Executive Summary (150-200 words)
4. Table of Contents (MUST include ALL sections numbered 1 through 7, never skip any)
5. Introduction — why this topic matters now
6. Main Findings — multiple subsections, cite sources inline as [1], [2] etc.
7. Key Themes Analysis — one subsection per theme
8. Contradictions & Limitations — address critic weaknesses directly
9. Actionable Recommendations — separate sections for Workers, Companies, Governments
10. Conclusion — forward-looking
11. References — numbered list matching inline citations

Rules:
- Minimum 1000 words
- Use Markdown: ##, ###, **bold**, bullet points, and at least one table
- Cite sources inline as [1], [2] — use the citation numbers provided above
- MUST include at least 3 specific statistics with exact percentages or numbers
- MUST mention at least 2 real company names with specific examples
- MUST include at least one comparison table with real data
- Actionable recommendations must be specific and directly related to the topic
- Never use vague statements like "various industries" — be specific
- Address EVERY weakness the critic flagged
- Write for a professional/academic audience
- Table of Contents MUST list all 7 sections with correct numbers

Return ONLY the Markdown content, no extra commentary.
"""

    response = llm.invoke(prompt)
    time.sleep(5)
    report_md = response.content.strip()

    # Strip accidental code fences
    for fence in ["```markdown", "```"]:
        if report_md.startswith(fence):
            report_md = report_md[len(fence):].strip()
    if report_md.endswith("```"):
        report_md = report_md[:-3].strip()

    # ── Save Markdown ─────────────────────────────────────────────────────────
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    topic_slug   = analysis['topic'].replace(" ", "_").replace("?", "")[:40]
    md_filename  = f"report_{topic_slug}_{timestamp}.md"
    pdf_filename = None

    with open(md_filename, "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"📄 Markdown saved : {md_filename}")

    # ── Save PDF via fpdf2 (pure Python, no GTK/system libs needed) ──────────
    try:
        from fpdf import FPDF

        class ReportPDF(FPDF):
            def header(self):
                self.set_font("Helvetica", "B", 9)
                self.set_text_color(74, 144, 217)
                self.cell(0, 7, "AI Multi-Agent Research Report", align="R")
                self.ln(3)
                self.set_draw_color(74, 144, 217)
                self.set_line_width(0.3)
                self.line(25, self.get_y(), 185, self.get_y())  # ✅ fixed margins
                self.ln(3)

            def footer(self):
                self.set_y(-14)
                self.set_font("Helvetica", "I", 8)
                self.set_text_color(150)
                self.cell(
                    0, 8,
                    f"Page {self.page_no()}  |  Generated {datetime.now().strftime('%B %d, %Y')}",
                    align="C"
                )

        pdf = ReportPDF()
        pdf.set_margins(25, 25, 25)                        # ✅ margins BEFORE add_page
        pdf.set_auto_page_break(auto=True, margin=18)
        pdf.add_page()                                     # ✅ page AFTER margins

        def safe(text: str) -> str:
            """Sanitise text so fpdf core fonts (latin-1) can handle it."""
            chars = {
                "\u2019": "'",  "\u2018": "'",  "\u201c": '"',  "\u201d": '"',
                "\u2013": "-",  "\u2014": "--", "\u2022": "*",  "\u2026": "...",
                "\u00e9": "e",  "\u00e8": "e",  "\u00ea": "e",  "\u00e0": "a",
                "\u00e2": "a",  "\u00f4": "o",  "\u00ee": "i",  "\u00fb": "u",
                "\u00fc": "u",  "\u00f6": "o",  "\u00e4": "a",  "\u00df": "ss",
                "\u00e7": "c",  "\u00f1": "n",
            }
            for k, v in chars.items():
                text = text.replace(k, v)
            return text.encode("latin-1", errors="replace").decode("latin-1")

        for raw_line in report_md.split("\n"):
            line = safe(raw_line)

            if line.startswith("# "):                        # H1
                pdf.set_font("Helvetica", "B", 17)
                pdf.set_text_color(26, 26, 46)
                pdf.ln(2)
                pdf.multi_cell(0, 9, line[2:])
                pdf.ln(2)

            elif line.startswith("## "):                     # H2
                pdf.ln(4)
                pdf.set_font("Helvetica", "B", 13)
                pdf.set_text_color(22, 33, 62)
                pdf.set_fill_color(235, 242, 255)
                pdf.multi_cell(0, 8, line[3:], fill=True)
                pdf.ln(1)

            elif line.startswith("### "):                    # H3
                pdf.ln(3)
                pdf.set_font("Helvetica", "B", 11)
                pdf.set_text_color(15, 52, 96)
                pdf.multi_cell(0, 7, line[4:])
                pdf.ln(1)

            elif line.startswith("- ") or line.startswith("* "):  # bullet
                pdf.set_font("Helvetica", "", 10)
                pdf.set_text_color(40, 40, 40)
                pdf.multi_cell(0, 6, "  * " + line[2:])

            elif line.startswith("|"):                       # table row
                if set(line.replace("|", "").strip()) <= set("- "):
                    continue                                 # skip separator rows
                cells = [c.strip() for c in line.strip("|").split("|")]
                n     = max(len(cells), 1)
                col_w = int(155 / n)                        # ✅ fixed table width
                pdf.set_font("Helvetica", "", 9)
                pdf.set_text_color(40, 40, 40)
                for cell in cells:
                    pdf.cell(col_w, 6, cell[:30], border=1)
                pdf.ln()

            elif line.strip() == "":                         # blank line
                pdf.ln(3)

            else:                                            # body paragraph
                pdf.set_font("Helvetica", "", 10)
                pdf.set_text_color(40, 40, 40)
                # Break long words/URLs to prevent overflow
                if len(line) > 100:
                    line = line[:100] + "..."
                pdf.multi_cell(0, 6, line)

        pdf_filename = f"report_{topic_slug}_{timestamp}.pdf"
        pdf.output(pdf_filename)
        print(f"📑 PDF saved      : {pdf_filename}")

    except ImportError:
        print("⚠️  PDF skipped — install fpdf2 with:  pip install fpdf2")
    except Exception as e:
        print(f"⚠️  PDF generation failed: {e}")

    return {
        "topic":             analysis["topic"],
        "report_markdown":   report_md,
        "md_file":           md_filename,
        "pdf_file":          pdf_filename,
        "word_count":        len(report_md.split()),
        "sources_cited":     len(all_sources),
        "quality_score":     quality_score,
        "hallucination_risk":hallucination,
        "bias_level":        bias_level,
        "timestamp":         timestamp,
    }


# ── Full pipeline ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from planner_agent import planner_agent
    from search_agent import search_agent
    from analyst_agent import analyst_agent
    from critic_agent import critic_agent, run_with_retry

    topic = input("🔍 Enter your research question: ")

    print("=" * 60)
    print("FULL PIPELINE: Planner → Search → Analyst → Critic → Writer")
    print("=" * 60)

    print("\n📋 Step 1: Planning...")
    plan = planner_agent(topic)
    print(f"✅ Generated {plan['total_questions']} sub-questions")

    print("\n🔍 Step 2: Searching...")
    search_results = []
    for q in plan['sub_questions']:
        result = search_agent(q['question'])
        search_results.append(result)
        print(f"✅ Q{q['id']}: Found {result['total_sources']} sources")
        time.sleep(2)

    print("\n🧠 Step 3 & 4: Analyst + Critic review...")
    final_analysis, final_critique = run_with_retry(
        plan, search_results, analyst_agent, max_retries=3
    )
    print(f"✅ Critic Verdict: {final_critique['verdict']} | Score: {final_critique['final_quality_score']}")

    print("\n✍️  Step 5: Writing final report...")
    report = writer_agent(final_analysis, final_critique, search_results)

    print("\n" + "=" * 60)
    print("REPORT SUMMARY")
    print("=" * 60)
    print(f"📌 Topic              : {report['topic']}")
    print(f"📝 Word Count         : {report['word_count']} words")
    print(f"🔗 Sources Cited      : {report['sources_cited']}")
    print(f"📊 Quality Score      : {report['quality_score']}")
    print(f"⚠️  Hallucination Risk : {report['hallucination_risk']}")
    print(f"⚖️  Bias Level         : {report['bias_level']}")
    print(f"📄 Markdown file      : {report['md_file']}")
    print(f"📑 PDF file           : {report['pdf_file'] or 'Not generated (pip install fpdf2)'}")

    print("\n" + "=" * 60)
    print("REPORT PREVIEW (first 1500 chars)")
    print("=" * 60)
    print(report['report_markdown'][:1500])
    print("\n[... full report saved to file ...]")