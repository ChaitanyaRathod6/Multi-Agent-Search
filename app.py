import streamlit as st
import time
from datetime import datetime

# Page config
st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide"
)

# Title
st.title("🔬 AI Multi-Agent Research System")
st.markdown("**Planner → Search → Analyst → Critic → Writer**")
st.divider()

# Input
topic = st.text_input(
    "🔍 Enter your research question:",
    placeholder="e.g. What is the impact of AI on jobs?"
)

# Run button
if st.button("🚀 Start Research", type="primary"):
    if not topic:
        st.error("Please enter a research question!")
    else:
        # Import agents
        from planner_agent import planner_agent
        from search_agent import search_agent
        from analyst_agent import analyst_agent
        from critic_agent import critic_agent, run_with_retry
        from writer_agent import writer_agent

        # Progress bar
        progress = st.progress(0)
        status = st.empty()

        # Step 1 — Planning
        status.info("📋 Step 1: Planning research questions...")
        plan = planner_agent(topic)
        progress.progress(20)
        st.success(f"✅ Generated {plan['total_questions']} sub-questions")

        # Show sub-questions
        with st.expander("📋 View Sub-Questions"):
            for q in plan['sub_questions']:
                st.write(f"**Q{q['id']}:** {q['question']}")

        # Step 2 — Searching
        status.info("🔍 Step 2: Searching the web...")
        search_results = []
        search_container = st.empty()

        for q in plan['sub_questions']:
            search_container.info(f"🔍 Searching: {q['question']}")
            result = search_agent(q['question'])
            search_results.append(result)
            time.sleep(2)

        progress.progress(50)
        search_container.empty()
        st.success(f"✅ Found sources for all {len(search_results)} questions")

        # Step 3 — Analyst + Critic
        status.info("🧠 Step 3 & 4: Analyzing and reviewing...")
        final_analysis, final_critique = run_with_retry(
            plan, search_results, analyst_agent, max_retries=3
        )
        progress.progress(80)
        st.success(f"✅ Critic Score: {final_critique['final_quality_score']} | Verdict: {final_critique['verdict']}")

        # Step 4 — Writing
        status.info("✍️ Step 5: Writing final report...")
        report = writer_agent(final_analysis, final_critique, search_results)
        progress.progress(100)
        status.empty()

        st.success("🎉 Research Complete!")
        st.divider()

        # Report Summary
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("📝 Word Count", report['word_count'])
        col2.metric("🔗 Sources", report['sources_cited'])
        col3.metric("📊 Quality Score", report['quality_score'])
        col4.metric("⚠️ Hallucination", report['hallucination_risk'])

        st.divider()

        # Show Report
        st.markdown("## 📄 Full Report")
        st.markdown(report['report_markdown'])

        st.divider()

        # Download buttons
        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                label="📄 Download Markdown",
                data=report['report_markdown'],
                file_name=report['md_file'],
                mime="text/markdown"
            )

        with col2:
            if report['pdf_file']:
                with open(report['pdf_file'], "rb") as f:
                    st.download_button(
                        label="📑 Download PDF",
                        data=f,
                        file_name=report['pdf_file'],
                        mime="application/pdf"
                    )