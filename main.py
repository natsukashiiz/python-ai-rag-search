import streamlit as st

from ai import ai_rag_search  # ฟังก์ชันของคุณ

st.set_page_config(page_title="AI RAG Search", layout="centered")
st.title("🔎 AI RAG Search")
st.write("Ask any question and get a detailed summary with sources and tags.")

# Input box
user_question = st.text_input("Enter your question:")

if st.button("Search"):
    if user_question.strip() == "":
        st.warning("Please enter a question first.")
    else:
        # Call your ai_rag_search function
        summary_json = ai_rag_search(user_question)

        # Display results
        st.subheader("Summary")
        st.write(summary_json.get("text", "No summary available."))

        st.subheader("Sources")
        sources = summary_json.get("sources", [])
        if sources:
            for src in sources:
                st.markdown(f"- [{src}]({src})")
        else:
            st.write("No sources found.")

        st.subheader("Tags")
        tags = summary_json.get("tags", [])
        if tags:
            st.write(", ".join(tags))
        else:
            st.write("No tags found.")

        st.write("Date:", summary_json.get("date", ""))
        
if __name__ == "__main__":
    if "__streamlitmagic__" not in locals():
        import streamlit.web.bootstrap

        streamlit.web.bootstrap.run(__file__, False, [], {})